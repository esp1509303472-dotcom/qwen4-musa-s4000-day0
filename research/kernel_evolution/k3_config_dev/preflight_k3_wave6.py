#!/usr/bin/env python3
"""CPU/static preflight for Wave6 k3 one-shot launch (no vLLM, no GPU)."""
from __future__ import annotations
import json, os, re, subprocess, sys
from pathlib import Path

HERE = Path("/workspace/qwen4_moe_plugin/wave6_k3_config")
SHARED = Path("/workspace/qwen4_moe_plugin")
WRAP = HERE / "run_k3_wave6.sh"
fails, warns = [], []

def ok(cond, msg, hard=True):
    print(("PASS " if cond else ("FAIL " if hard else "WARN ")) + msg)
    if not cond:
        (fails if hard else warns).append(msg)

print("=== 1. dry-run wrapper (CPU only; no vllm serve) ===")
env = os.environ.copy()
env.update({"DRY_RUN": "1", "ARM": "k3"})
out = subprocess.check_output(["bash", str(WRAP)], env=env, text=True)
m = re.search(r"SPEC_JSON=(\{.*\})", out)
c = re.search(r"COMP_JSON=(\{.*\})", out)
ok(bool(m and c), "DRY_RUN emitted SPEC_JSON/COMP_JSON")
sj = json.loads(m.group(1)); cj = json.loads(c.group(1))
ok(sj == {"method": "mtp", "num_speculative_tokens": 3}, f"k3 spec JSON {sj}")
ok(cj.get("cudagraph_capture_sizes") == [4, 64, 256] and cj.get("max_cudagraph_capture_size") == 256,
   "k3 capture sizes [4,64,256] max 256")
ok(cj.get("mode") == "VLLM_COMPILE" and cj.get("cudagraph_mode") == "FULL_DECODE_ONLY"
   and cj.get("custom_ops") == ["all"], "compilation JSON mode/ops")
ok("--max-num-batched-tokens 2048" in out, "max-num-batched-tokens=2048 (max prefill MoE M)")
ok("--tensor-parallel-size 4" in out and "--max-num-seqs 64" in out, "TP=4 max_num_seqs=64")
ok("vllm serve" in out and "--port 8000" in out, "command is vllm serve :8000 (dry run only)")

def env_val(name):
    mm = re.search(rf"^{re.escape(name)}=(\S*)$", out, re.M)
    return mm.group(1) if mm else None

def mlist(name):
    v = env_val(name)
    return [int(x) for x in v.split(",")] if v else []

fm_max = env_val("QWEN4_FAST_MOE_MAX_M")
dmax = env_val("QWEN4_MTP_DRAFT_W4A16_MAX_M")
ok(fm_max == "2048", f"QWEN4_FAST_MOE_MAX_M={fm_max} (2048 covers prefill max M)")
ok(dmax == "2048", f"QWEN4_MTP_DRAFT_W4A16_MAX_M={dmax} (actual supported var name)")
ok(env_val("QWEN4_MTP_DRAFT_MAX_M") is None,
   "QWEN4_MTP_DRAFT_MAX_M is NOT exported (unsupported alias; plugin ignores it)")
fm_pre = mlist("QWEN4_FAST_MOE_PREWARM_M")
dr_pre = mlist("QWEN4_MTP_DRAFT_W4A16_PREWARM_M")
print(f"INFO target prewarm={fm_pre} draft prewarm={dr_pre}")
ok({4, 64, 256} <= set(fm_pre), "target prewarm covers capture graph Ms {4,64,256}")
ok({4, 64, 256} <= set(dr_pre), "draft prewarm covers capture graph Ms {4,64,256}")
ok(320 in fm_pre and 320 in dr_pre, "legacy M=320 present in both prewarm lists (optional, not a k3 graph M)")
ok(2048 in fm_pre, "target prewarm includes M=2048 for eager full prefill chunk (shared ws)")
ok(2048 not in dr_pre, "draft prewarm omits 2048 (shared cache with target; optional)")

print("\n=== 2. graph shape coverage (prune math) ===")
caps = [4, 64, 256]
# target verify q=4: num_reqs = tokens/4 -> 1,16,64; prune keeps {1,64}
def kept(q, tokens_list, max_reqs=64, prune=True):
    out_ms = []
    for tok in tokens_list:
        nr = tok // q
        if not prune or nr in (1, max_reqs):
            out_ms.append(tok)
    return out_ms
tgt = kept(4, caps)
dpre = kept(4, caps)  # draft prefill uses same prune
ddec = kept(1, [t for t in caps if t <= 64], max_reqs=64, prune=False)
print(f"INFO captured M: target={tgt} draft_prefill={dpre} draft_decode={ddec}")
graph_M = sorted(set(tgt) | set(dpre) | set(ddec))
ok(graph_M == [4, 64, 256], f"union graph MoE M={graph_M}")
ok(set(graph_M) <= set(fm_pre) and set(graph_M) <= set(dr_pre), "prewarm exactly covers all graph M")
ok(3 not in graph_M and 192 not in graph_M and 320 not in graph_M,
   "3/192/320 are not k3 graph Ms (leftovers/legacy; harmless)")

print("\n=== 3. MTP draft W4A16 plugin audit ===")
d2 = (SHARED / "track_d2_mtp_debug/patch_mtp_draft_w4a16_moe.py").read_text()
ok('ENV_MAX_M = "QWEN4_MTP_DRAFT_W4A16_MAX_M"' in d2, "D2 reads QWEN4_MTP_DRAFT_W4A16_MAX_M")
ok('_PREWARM_MS = (3, 64, 192, 256)' in d2, "D2 default prewarm still omits M=4 (override required)", hard=False)
ok("m <= 0 or m > max_m or k != 2048" in d2, "proxy M guard uses max_m and k=2048")
ok('if key not in _PREWARMED:' in d2 and 'if _is_capturing():' in d2 and 'return False' in d2,
   "unwarmed capture falls back (no allocation in capture) -> prewarm must cover graph M")
ok('_TRACK_A_DIR = "/workspace/qwen4_moe_plugin/track_a_fast_moe"' in d2, "D2 uses FastMoE fast_moe module path")
t4 = (SHARED / "qwen4_moe_plugin_impl/patch_s4000_w4a16.py").read_text()
ok('import qwen4_fast_moe as _fast_moe_mod' in t4, "FastMoE imports same qwen4_fast_moe module (shared ws cache)")
ok('QWEN4_FAST_MOE_PREWARM_M", "3,4,5,64,192,256,320"' in t4,
   "FastMoE default prewarm includes graph Ms + 320")
ok("QWEN4_MTP_DRAFT_MAX_M" not in d2 and "QWEN4_MTP_DRAFT_MAX_M" not in t4,
   "unsupported QWEN4_MTP_DRAFT_MAX_M not referenced in plugin")
# workspace sizing identical to qwen4_fast_moe.workspace_sizes
def ws_bytes(M, topk=8, E=256, H=2048, I=128):
    routes = M * topk; min_e = min(routes, E)
    max_blocks = (routes + 7 * min_e) // 8
    return ((max_blocks * 8 + max_blocks + 1) * 4
            + routes * I * 2 + routes * H * 2)
for M in (4, 64, 192, 256, 320, 2048):
    print(f"INFO fast_moe ws M={M}: {ws_bytes(M)/1e6:.2f} MB")
tot = sum(ws_bytes(M) for M in sorted(set(fm_pre) | set(dr_pre)))
print(f"INFO union prewarm workspace (shared target+draft cache): {tot/1e6:.2f} MB")
ok(ws_bytes(2048) < 80e6, f"MAX_M=2048 workspace {ws_bytes(2048)/1e6:.1f} MB (moderate, shared)")
ok("m > max_m" in d2 and fm_max == "2048",
   "MAX_M=2048 removes fallback for prefill chunks 513..2048 (memory caveat noted)")

print("\n=== 4. WMMA dynamic QSA indexer PAGE=144 QLEN=4 support ===")
j3w = (SHARED / "track_j3_indexer/qsa_score_wmma.py").read_text()
j3m = (SHARED / "track_j3_indexer/score_qsa_wmma_j3.mu").read_text()
j3f = (SHARED / "track_j3_indexer/qsa_dynamic_indexer_fast.py").read_text()
ok("SUPPORTED_PAGES = (136, 144, 288, 544, 576)" in j3w, "J3 wrapper SUPPORTED_PAGES includes 144")
ok("SUPPORTED_QLEN = (1, 2, 3, 4)" in j3w, "J3 wrapper SUPPORTED_QLEN includes 4")
ok("LP(Q,144)" in j3m and "LQ(4)" in j3m, "J3 .mu instantiates page 144 and qlen 4")
try:
    syms = subprocess.check_output(["nm", "-DC", str(SHARED / "track_j3_indexer/libqsa_score_wmma_j3.so")],
                                   text=True, stderr=subprocess.DEVNULL)
except Exception as e:
    syms = ""
    ok(False, f"nm failed: {e}", hard=False)
ok("qsa_score_wmma_j3_kernel<4, 144, 2, 1, 0>" in syms
   and "qsa_score_wmma_j3_kernel<4, 144, 2, 1, 2048>" in syms,
   "libqsa_score_wmma_j3.so has <QLEN=4,PAGE=144,short=0/2048> symbols")
ok("q_len not in _fast_score.SUPPORTED_QLEN" in j3f and "comp_page not in _fast_score.SUPPORTED_PAGES" in j3f,
   "J3 eligibility accepts q_len=4 and page=144")
ok("if num_reqs % world == 0:" in j3f, "J3 TP shard parity guard num_reqs % world == 0")
ok('num_reqs = M // q_len' in j3f, "J3 derives num_reqs = M // q_len")
print("INFO J3 shapes: target/draft prefill M4 q4->reqs1 (non-shard), M64 q4->reqs16 (shard), "
      "M256 q4->reqs64 (shard); draft decode M4 q1->reqs4 (shard), M64 q1->reqs64 (shard)")
ok(256 % 4 == 0 and (256 // 4) % 4 == 0, "q_len=4 rows=256 -> num_reqs=64 satisfies %4 parity")
ok((4 // 4) % 4 != 0 and (64 // 4) % 4 == 0, "M=4 q4 num_reqs=1 falls back non-sharded; M=64 q4 reqs=16 shards")
ok(env_val("QWEN4_QSA_FAST_TP_SHARD") is None, "TP shard option unset by default (non-sharded safe path)")
# workspace budget page144 table_width32
cols = 32 * 144
for M in (4, 64, 256):
    wsb = M * cols * 4
    ok(wsb <= 128 * 1024 * 1024, f"J3 workspace M={M} cols={cols} logits={wsb/1e6:.2f}MB <= 128MB")
ok(144 % 16 == 0 and 144 // 4 == 36, "page144 divisible by 16 (AA guard) and by 4 (compressed group)")

print("\n=== 5. QSA WMMA sparse WMMA q_len=4 / page144 ===")
aa = (SHARED / "main_phase5/patch_qsa_sparse_wmma.py").read_text()
aamu = (SHARED / "track_aa_sparse_wmma/qsa_sparse_wmma.mu").read_text()
ok("q_len not in (1, 2, 3, 4) or num_tokens % q_len" in aa, "AA guard accepts q_len 1..4")
ok("page_size < 16 or page_size % 16" in aa, "AA page guard accepts 144")
ok("if(ps == 288)" in aamu and "else {" in aamu and "LAUNCH_ONE(0" in aamu,
   "AA kernel page144 uses generic runtime PAGE_T=0 path (supported, slower)")
ok("if(ps == 144)" in aamu, "AA has page144 template specialization", hard=False)
ok("pages 288/544/576" in (SHARED / "track_aa_sparse_wmma/validate_aa.py").read_text()
   or "page in [288,576]" in (SHARED / "track_aa_sparse_wmma/validate_aa.py").read_text(),
   "AA validate log coverage only 288/544/576 -> page144 GPU numeric validation gap", hard=False)

print("\n=== 6. D2 metadata / draft decode / plugin wiring ===")
md = (SHARED / "qwen4_moe_plugin_impl/patch_qsa_draft_metadata.py").read_text()
ok("def _is_uniform_q1" in md and "uniform_q1 = _is_uniform_q1(metadata, num_tokens)" in md,
   "D2 metadata uniform-q1 detection present (k3 draft decode q=1)")
ok("def update_draft_decode_metadata" in md and "supports_draft_decode_metadata_update = True" in md,
   "D2 metadata in-place update patched on builder")
ok("ALL TRACK_D2 QSA METADATA GPU2 CAPTURE TESTS PASSED" in
   (SHARED / "track_d2_mtp_debug/log_test_qsa_metadata_gpu2.txt").read_text(),
   "metadata hardened update GPU capture tests PASS")
ok(env_val("QWEN4_QSA_INPLACE_DRAFT_METADATA") == "1", "in-place draft metadata enabled=1")
init = (SHARED / "qwen4_moe_plugin_impl/__init__.py").read_text()
for s in ("installed FP8 QSA KV 8-bit QSA KV hook", "installed Triton sparse QSA sparse QSA attention",
          "installed WMMA dynamic QSA indexer fast dynamic QSA indexer",
          "installed MTP draft MTP draft W4A16 MoE", "installed MTP draft MTP draft fc-local patch",
          "installed MTP draft selective graph sync (target_only)"):
    ok(s in init, f"__init__.py install marker: {s}")
ok(env_val("QWEN4_QSA_INDEXER_J3") == "1" and env_val("QWEN4_QSA_SPARSE_WMMA") == "1"
   and env_val("QWEN4_QSA_DYNAMIC_INDEXER") == "1", "J3/AA/dynamic indexer envs all 1")
ok(env_val("QWEN4_QSA_DISABLE_ROPE_POS_CACHE") == "1" and env_val("QWEN4_QSA_ALLOW_MROPE") == "1",
   "J3 rope-cache disabled + mrope allow=1")

print("\n=== 7. shared launcher staleness / config consistency ===")
shared_cfg = (SHARED / "track_cfg_k3/cfg_env.sh").read_text()
old_pre = (SHARED / "track_cfg_k3/preflight_cfg.py").read_text()
ok('QWEN4_FAST_MOE_MAX_M:-2048' in shared_cfg and 'QWEN4_MTP_DRAFT_W4A16_MAX_M:-2048' in shared_cfg,
   "shared cfg_env defaults MAX_M=2048 (current)")
ok('"QWEN4_FAST_MOE_MAX_M=512"' in old_pre,
   "shared track_cfg_k3/preflight_cfg.py stale (hardcodes 512): will fail if run", hard=False)
ok('DRAFT_PREWARM_DEFAULT="3,4,64,192,256"' in shared_cfg,
   "shared cfg_env k3 default draft prewarm lacks 320; wrapper overrides to include 320", hard=False)
ok((SHARED / "track_cfg_k3/run_cfg_outer.sh").is_file()
   and (SHARED / "track_cfg_k3/run_cfg_inner.sh").is_file(),
   "shared outer/inner launcher present (not modified)")

print("\n=== RESULT ===")
print(f"WAVE6_K3_PREFLIGHT: {'FAIL' if fails else 'PASS'} (hard_fails={len(fails)}, warnings={len(warns)})")
for w in warns: print("  WARN:", w)
for f in fails: print("  FAIL:", f)
sys.exit(1 if fails else 0)
