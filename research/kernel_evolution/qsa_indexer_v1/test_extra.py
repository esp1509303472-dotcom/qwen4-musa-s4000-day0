import os, sys, math, torch, types
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0"); os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
import qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig

def page_test():
    print("== packet page size tests ==")
    all_ok = True
    for page in (288, 544, 576):
        seqs = [1500, 3072, 8192, 32768] * 2
        max_comp = max(seqs) // 4
        ptw = int(math.ceil(max_comp / page))
        s = T.make_setup(3, 8, seqs, page_size=page, table_width=ptw, seed=200 + page)
        rb, cb = T.clone_caches(s)
        out_ref, raw_ref, comp_ref = T.run_reference(s, rb, cb)
        T.reset_caches(s, rb, cb); s['out'].fill_(-7)
        out_dyn = T.run_dynamic_eager(s)
        ok = T.cmp_results(s, out_ref, raw_ref, comp_ref, out_dyn, s['raw_kv'], s['comp_kv'],
                           f"page={page} ptw={ptw} cols={ptw*page}")
        print("  ok", ok)
        all_ok = all_ok and ok
        del s; torch.musa.empty_cache()
    return all_ok

def prefill_test():
    print("== prefill >2048 fallback test ==")
    s = T.make_setup(3, 1, [66560], seed=301)
    # turn metadata into a single-request prefill of 3 tokens at end of 66560 context
    for meta in (s['raw_meta'], s['comp_meta']):
        meta.num_decodes = 0
        meta.num_decode_tokens = 0
        meta.num_prefills = 1
        meta.num_prefill_tokens = 3
        meta.decode_query_len = 0
        meta.max_query_len = 3
        meta.max_seq_len = 66560
    s['fake']._raw_meta.num_decodes = 0; s['fake']._comp_meta.num_decodes = 0
    s['out'].fill_(-7)
    try:
        qdi._dynamic_forward(s['fake'], s['projected_qk'], s['positions'], out=s['out'], attn=s['attn'])
        torch.musa.synchronize()
        print("  prefill fallback succeeded; count cols", s['out'][:,2051].tolist())
        ok = True
    except Exception as e:
        print("  prefill fallback FAILED", type(e).__name__, str(e)[:300])
        ok = False
    return ok

def env_budget_test():
    print("== env logits budget M=256 68K ==")
    old = os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB")
    os.environ["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = "128"
    s = T.make_setup(4, 64, [66560]*64, seed=401)
    try:
        qdi._dynamic_forward(s['fake'], s['projected_qk'], s['positions'], out=s['out'], attn=s['attn'])
        torch.musa.synchronize()
        wss = [v for k,v in qdi._WORKSPACES.items() if k[1]==256]
        print("  M=256 ok; workspace MB", [round(w['bytes']/1e6,2) for w in wss],
              "budget MB", qdi._max_logits_bytes()/1e6)
        ok = bool(wss) and wss[0]['bytes'] <= qdi._max_logits_bytes()
    except Exception as e:
        print("  M=256 FAILED", type(e).__name__, str(e)[:300]); ok=False
    finally:
        if old is None: os.environ.pop("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", None)
        else: os.environ["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = old
    return ok

def skip_topk_test():
    print("== skip_topk cache-only test ==")
    s = T.make_setup(3, 8, [3072]*8, seed=501, skip_topk=True)
    rb, cb = T.clone_caches(s)
    out_ref, raw_ref, comp_ref = T.run_reference(s, rb, cb)
    T.reset_caches(s, rb, cb); s['out'].fill_(-7)
    qdi._dynamic_forward(s['fake'], s['projected_qk'], s['positions'], out=s['out'], attn=s['attn'])
    torch.musa.synchronize()
    ok = torch.equal(s['raw_kv'], raw_ref) and torch.equal(s['comp_kv'], comp_ref) and bool((s['out']==-7).all())
    print("  caches exact & out untouched:", ok)
    return ok

def main():
    torch.musa.set_device(0)
    okp = page_test()
    okpre = prefill_test()
    oke = env_budget_test()
    oks = skip_topk_test()
    print("EXTRA OK:", okp, okpre, oke, oks)

if __name__ == "__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
