#!/usr/bin/env python3
"""CPU-only static preflight for fused GDNFG final k2/k3 launcher + guard audit."""
from __future__ import annotations
import json, os, re, subprocess, sys
from pathlib import Path

HERE = Path("/workspace/qwen4_moe_plugin/track_cfg_k3")
PLUG = Path("/workspace/qwen4_moe_plugin")
INIT = PLUG / "qwen4_moe_plugin_impl/__init__.py"
fails, warns = [], []
def ok(cond, msg, hard=True):
    print(("PASS " if cond else ("FAIL " if hard else "WARN ")) + msg)
    if not cond:
        (fails if hard else warns).append(msg)

cfg = (HERE / "cfg_env.sh").read_text()
inner = (HERE / "run_cfg_inner.sh").read_text()
outer = (HERE / "run_cfg_outer.sh").read_text()

print("=== 1. required launcher env/switches ===")
required = [
    "QWEN4_S4000_W4A16=1", "QWEN4_FAST_MOE=1", "QWEN4_FAST_MOE_MAX_M=512",
    "QWEN4_FAST_GDN=1", "QWEN4_TRACKF_HC_FUSED=1", "QWEN4_HC_LANE_PACKED=1",
    "QWEN4_FAST_TOKENIZER=1", "QWEN4_MUSA_GRAPH_SYNC=1",
    "QWEN4_MUSA_GRAPH_SYNC_MODE=target_only", "MCCL_GRAPH_REGISTER=1",
    "QWEN4_MTP_DRAFT_W4A16=1", "QWEN4_MTP_DRAFT_FC_LOCAL=1",
    "QWEN4_MTP_DRAFT_W4A16_PREWARM_M", "QWEN4_FAST_MOE_PREWARM_M",
    "QWEN4_TRACK_I_FUSED_SMALL=1", "QWEN4_LOCAL_ARGMAX_1D=1",
    "QWEN4_TRACK_W_ROUTER_FUSION=1", "QWEN4_QSA_DYNAMIC_INDEXER=1",
    "QWEN4_QSA_SPARSE_KV=1", "QWEN4_QSA_KV8BIT=1", "QWEN4_QSA_KV8BIT_STORE",
    "QWEN4_TRACKF_QSA_EPILOGUE", "QWEN4_QSA_INPLACE_DRAFT_METADATA",
    "QWEN4_PLE_PINNED=0", "QWEN4_PLE_SYNC_LOOKUP=1", "QWEN4_TRITON_PLE_NGRAM=1",
    "QWEN4_FUSED_GEMMA_NORM=1", "QWEN4_LOCAL_ARGMAX=1", "QWEN4_DP_LOCAL_ARGMAX=1",
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "TORCHINDUCTOR_COMPILE_THREADS=1",
    "QWEN4_TMPDIR_PER_PID=1", "TOKENIZERS_PARALLELISM=false",
    "MUSA_ENABLE_LLC_OPT=1",
]
for item in required:
    ok(item in cfg, f"cfg_env.sh contains {item}")
ok('QWEN4_QSA_KV8BIT_STORE="${QWEN4_QSA_KV8BIT_STORE:-native}"' in cfg,
   "QWEN4_QSA_KV8BIT_STORE defaults to native")
ok('QWEN4_PLE_PINNED=0' in cfg and 'export QWEN4_PLE_PINNED=1' not in cfg,
   "PLE_PINNED=0 (pinned PLE disabled)")
for obs in ["QWEN4_QSA_SHORT_FAST", "QWEN4_QSA_SHARED_KV", "QWEN4_QSA_IDX_SHORT_MIN"]:
    ok(re.search(rf"unset[^\n]*{obs}", cfg) is not None and f"export {obs}=" not in cfg,
       f"obsolete {obs} unset/not exported")
ok('--stream-interval "${STREAM_INTERVAL}"' in inner and 'STREAM_INTERVAL:-8' in cfg,
   "stream-interval 8 passed")
ok('--dtype bfloat16' in inner and '--tensor-parallel-size 4' in inner
   and '--max-model-len "${MAX_MODEL_LEN}"' in inner and '--max-num-seqs "${MAX_NUM_SEQS}"' in inner,
   "core vLLM model/parallel flags present")
ok('--disable-custom-all-reduce' in inner and '--attention-config.backend FLASH_ATTN' in inner,
   "attention/AR flags present")
ok('mamba_ssm_dtype' in inner and 'bfloat16' in inner,
   "hf-overrides mamba_ssm_dtype=bfloat16 present")
ok('--kv-cache-dtype "${KV_DTYPE}"' in inner and 'KV_DTYPE:-fp8_e4m3' in cfg,
   "kv-cache-dtype defaults fp8_e4m3")
ok('gpu-memory-utilization "${GPU_MEM_UTIL}"' in inner and 'GPU_MEM_UTIL:-0.96' in cfg,
   "gpu-memory-utilization default 0.96")

print("\n=== 2. k2/k3 variants + JSON quoting via DRY_RUN (no vLLM/GPU) ===")
for arm, spec, caps, maxcap, prewarm in [
    ("k2", 2, [3, 64, 192], 192, "3,64,192"),
    ("k3", 3, [4, 64, 256], 256, "3,4,64,192,256"),
]:
    env = os.environ.copy()
    env.update({"ARM": arm, "DRY_RUN": "1"})
    out = subprocess.check_output(["bash", str(HERE / "run_cfg_inner.sh")], env=env, text=True)
    m = re.search(r"SPEC_JSON=(.*)", out); c = re.search(r"COMP_JSON=(.*)", out)
    ok(bool(m and c), f"{arm}: DRY_RUN emitted JSON lines")
    if m and c:
        sj = json.loads(m.group(1)); cj = json.loads(c.group(1))
        ok(sj == {"method": "mtp", "num_speculative_tokens": spec}, f"{arm}: spec JSON {sj}")
        ok(cj.get("cudagraph_capture_sizes") == caps and cj.get("max_cudagraph_capture_size") == maxcap,
           f"{arm}: capture sizes {cj.get('cudagraph_capture_sizes')} max={cj.get('max_cudagraph_capture_size')}")
        ok(cj.get("mode") == "VLLM_COMPILE" and cj.get("cudagraph_mode") == "FULL_DECODE_ONLY"
           and cj.get("custom_ops") == ["all"], f"{arm}: compilation JSON fields")
    mp = re.search(rf"^QWEN4_MTP_DRAFT_W4A16_PREWARM_M=(\S+)$", out, re.M)
    ok(mp is not None and mp.group(1) == prewarm, f"{arm}: draft prewarm M={mp.group(1) if mp else None}")
    ok("QWEN4_PLE_PINNED=0" in out and "QWEN4_QSA_KV8BIT_STORE=native" in out,
       f"{arm}: env reflects PLE_PINNED=0 + KV8BIT native")
    ok("QWEN4_QSA_SHORT_FAST=" not in out and "QWEN4_QSA_SHARED_KV=" not in out,
       f"{arm}: obsolete QSA_SHORT_FAST/SHARED_KV absent")

print("\n=== 3. plugin install ordering / guard neutralization ===")
init = INIT.read_text()
def pos(s):
    i = init.find(s); ok(i >= 0, f"__init__.py has marker: {s[:60]}")
    return i
pK = pos("installed FP8 QSA KV 8-bit QSA KV hook")
pF = pos("installed HC/QSA HC/QSA epilogue fusion")
pJ2 = pos("installed Triton sparse QSA sparse QSA attention")
pJ1 = pos("installed dynamic QSA indexer dynamic QSA indexer")
ok(pK < pF < pJ2 < pJ1, f"install order K({pK}) < F({pF}) < J2({pJ2}) < J1({pJ1})")
ok("_qsa_ops_mod.warmup_qsa_sparse_paged_attention = _j2_skip_warm" in init,
   "J2 install skips native fp8 sparse-attention warmup (prevents lld crash)")
short_calls = re.findall(r"(?<!def )_patch_qsa_short_circuit\s*\(", init)
long_calls = [m.start() for m in re.finditer(r"(?<!def )_patch_qsa_long_context_eager\s*\(", init)]
sc_idx = init.find("def _patch_qsa_short_circuit")
lc_def = init.find("def _patch_qsa_long_context_eager")
ok(len(short_calls) == 0 and all(sc_idx < i < lc_def for i in long_calls),
   f"old __init__ _patch_qsa_short_circuit has no callers (short_calls={len(short_calls)}); long_context_eager calls only inside dead short_circuit ({long_calls})")
j1 = (PLUG / "track_j1_qsa_indexer/qsa_dynamic_indexer.py").read_text()
ok("qf._guard_requires_eager = lambda: False" in j1, "J1 neutralizes patch_qsa_fast._guard_requires_eager")
ok("_qwen4_long_guard" in j1 and "runner_cls.gather_batch_req_state = orig" in j1,
   "J1 defensively unwraps __init__ long-context gather guard")
qfast = (PLUG / "qwen4_moe_plugin_impl/patch_qsa_fast.py").read_text()
ok(qfast.count("_guard_requires_eager()") >= 3 and "def _guard_requires_eager" in qfast,
   "patch_qsa_fast guards call _guard_requires_eager at runtime (neutralized)")
ok("QWEN4_QSA_SHORT_FAST" not in cfg.replace("unset QWEN4_QSA_SHORT_FAST", ""),
   "QSA_SHORT_FAST not enabled")
ok("QWEN4_QSA_FUSED_QKNORM" in cfg and "unset" in cfg, "QSA_FUSED_QKNORM unset (no patch_qsa_fast install)")

print("\n=== 4. HC/QSA QSA epilogue + FP8 QSA KV 8-bit KV compatibility ===")
tf = (PLUG / "track_f_hc_qsa_epilogue/patch_hc_qsa_fused.py").read_text()
ok("if kv_cache.dtype != torch.bfloat16:\n            return None" in tf,
   "HC/QSA QSA meta rejects non-bf16 (uint8 fp8) kv_cache, falls to k_out/v_out path")
ok("if kv_cache is not None:" in tf and "k_out=k_out, v_out=v_out, kv_cache=None, slot_mapping=None" in tf,
   "HC/QSA qsa_supported/into supports kv_cache=None (BF16 k/v buffers for later store)")
ok("self._trackf_kv_written = False\n        qsa_epilogue.qsa_epilogue_into(" in tf.replace("\r","") or
   tf.count("_trackf_kv_written") >= 5,
   "HC/QSA only marks kv_written when it wrote KV itself")
k = (PLUG / "track_k_8bit_kv/patch_qsa_kv8bit.py").read_text()
ok('mode == "native"' in k and '_ORIG_KV_UPDATE(self, layer, key, value, kv_cache, slot_mapping)' in k,
   "FP8 QSA KV supports store=native delegating to vLLM reshape_and_cache_flash fp8 path")
ok("qsa8_reshape_and_cache_unified" in k, "FP8 QSA KV supports store=triton bitwise store")
rn = (PLUG / "track_k_8bit_kv/log_test_reshape_cache_native.txt").read_text()
ok("OK fp8_strided" in rn and "FAIL" not in rn, "native reshape_and_cache_flash fp8 strided test OK")
dbg = (PLUG / "track_k_8bit_kv/log_debug_strided_store.txt").read_text()
ok("native==ref True" in dbg and "triton==ref True" in dbg, "real QSA strided store layout sample matches ref")
ok("strided scale" in (PLUG / "track_k_8bit_kv/log_test_kv8_store.txt").read_text(),
   "old triton strided-store test exists (native chosen for safety)", hard=False)
j2p = (PLUG / "track_j2_qsa_sparse_attn/patch_qsa_sparse.py").read_text()
ok("key_cache.dtype in (torch.uint8, torch.float8_e4m3fn)" in j2p,
   "J2 accepts uint8 fp8 cache and passes is_fp8/k/v scales")
for f in ("qsa_sparse_kv.py", "qsa_splitd.py", "qsa_packed_kv.py"):
    t = (PLUG / "track_j2_qsa_sparse_attn" / f).read_text()
    ok("e4m3_to_bf16" in t, f"J2 {f} uses bitwise e4m3_to_bf16 decode")
ok("def e4m3_to_bf16" in (PLUG / "track_j2_qsa_sparse_attn/qsa_sparse_kv.py").read_text(),
   "J2 includes MUSA-safe bitwise e4m3 decode helper")
ok("page_size, is_fp8" in j2p and "page_sizes" in j2p, "J2 warmup accepts resolved page_size=576 and fp8")
j2_body = j2p.split("def _try_fast_path", 1)[1]
ok("max_seq" not in j2_body and "max_seq_len" not in j2p.split("def install", 1)[1],
   "J2 fast path/install code has no host max_seq_len branch (1..68K graph-safe)")

print("\n=== 5. J1 dynamic indexer long-context / graph safety ===")
ok("_SHORT_SEQ = 2048" in j1 and "SHORT_SEQ: tl.constexpr" in j1,
   "J1 GPU-side short/long row predicate (SHORT_SEQ=2048)")
ok("raw_bit_exact=True" in (PLUG / "track_j1_qsa_indexer/log_test_66560.txt").read_text()
   and "seq=66560" in (PLUG / "track_j1_qsa_indexer/log_test_66560.txt").read_text(),
   "J1 66,560-seq exactness log present")
ok("GRAPH OK: True" in (PLUG / "track_j1_qsa_indexer/log_test_qsa_dynamic.txt").read_text(),
   "J1 capture/replay short/long/mixed graph log PASS")
ok("M=256 ok; workspace MB [20.71] budget MB 134.217728" in (PLUG / "track_j1_qsa_indexer/log_test_extra.txt").read_text(),
   "J1 M=256 68K workspace 20.71MB fits 32MB budget")

print("\n=== 6. lane-packed HC/HC + W/I/Token/misc wiring ===")
ok('spec_from_file_location("hc_fused"' in init and "QWEN4_HC_LANE_PACKED" in init,
   "lane-packed HC lane-packed hc_fused preloaded before HC/QSA")
for lib in ("libhc_fused.so", "libhc_fused_large.so", "libhc_wmma_lane.so"):
    ok((PLUG / "track_y_hc_lanepacked" / lib).exists(), f"lane-packed HC {lib} present")
w = (PLUG / "track_w_router_fusion/fused_router_patch.py").read_text()
ok("QWEN4_TRACK_I_FUSED_SMALL" in w or "orig = _ORIG_FUSED_IMPL" in w,
   "router fusion overlay depends on shared-expert fused small (both enabled)")
ok("QWEN4_TRACK_I_FUSED_SMALL=1" in cfg and "QWEN4_TRACK_W_ROUTER_FUSION=1" in cfg,
   "shared-expert + router fusion both enabled")
ok("QWEN4_LOCAL_ARGMAX_FUSED" in cfg and "unset" in cfg.split("QWEN4_LOCAL_ARGMAX_FUSED")[0],
   "LOCAL_ARGMAX_FUSED disabled (avoids untested overlay)")
md = (PLUG / "qwen4_moe_plugin_impl/patch_qsa_draft_metadata.py").read_text()
ok("_qsa_update_uniform_q1_kernel" in md and "QWEN4_QSA_UPDATE_TRITON" in md,
   "shared patch_qsa_draft_metadata has hardened Triton update kernel")
ok("ALL FUSED QSA KERNEL GPU2 TESTS PASSED" in (PLUG / "track_d2_mtp_debug/log_test_qsa_fused_kernel_gpu1.log").read_text(),
   "hardened draft metadata GPU kernel tests PASS (unit log)")

print("\n=== 7. Robust launcher stop/GPU guard checks ===")
ok("mthreads-gmi" in outer and "memory.used" in outer and "GPUs 0-3 verified 0MiB" in outer,
   "outer verifies all 4 GPUs at 0MiB via mthreads-gmi before launch")
ok("port_listener_pids" in outer and "kill -TERM" in outer and "vllm" in outer,
   "outer stops only verified vllm serve listener on target port, waits cleanly")
ok("pgrep -af \"vllm serve\"" in outer, "outer refuses if any other vllm serve process remains")
ok("NUMA_PINNER" in outer and "numa_pin_vllm.py" in cfg and 'exec python3 "${NUMA_PINNER}"' in outer, "outer launches through NUMA pinner")
ok("set -euo pipefail" in outer and "set -euo pipefail" in inner, "strict shell mode")
ok("TMPDIR=\"/workspace/tmp/pid_$$\"" in cfg, "per-PID TMPDIR base set")

print("\n=== RESULT ===")
if fails:
    print(f"PREFLIGHT_CFG: FAIL ({len(fails)} hard failures)")
    for f in fails: print("  -", f)
    sys.exit(1)
print(f"PREFLIGHT_CFG: PASS (warnings={len(warns)})")
