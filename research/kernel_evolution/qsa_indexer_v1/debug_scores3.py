import os, sys, torch, types
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0"); os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
import qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.models.qwen4_exp.nvidia.indexer_qsa import _gemma_rmsnorm, apply_qsa_rope

def main():
    torch.musa.set_device(0)
    s=T.make_setup(3,64,[66560]*64,seed=160)
    raw_base, comp_base=T.clone_caches(s)
    out_ref, raw_ref, comp_ref=T.run_reference(s, raw_base, comp_base)
    T.reset_caches(s, raw_base, comp_base); s['out'].fill_(-7)
    out_dyn=T.run_dynamic_eager(s)
    M=s['M']
    for r in [97,150]:
        a=out_dyn[r,:2051].cpu(); b=out_ref[r,:2051].cpu()
        if not torch.equal(a,b):
            print("row",r,"diffcols",int((a!=b).sum()))
            diff=(a!=b).nonzero().flatten().tolist()
            fs=s['fake']; req=r//s['q_len']
            pqk=s['projected_qk'][r:r+1,:512].reshape(1,4,128)
            q=_gemma_rmsnorm(pqk.reshape(-1,128), fs.q_layernorm).reshape_as(pqk)
            q=apply_qsa_rope(fs.rotary_emb, s['positions'][r:r+1], q).to(torch.bfloat16)
            def score(col):
                blk=col//4; pg=blk//136; off=blk%136
                phys=int(s['comp_bt'][req,pg].item())
                k=comp_ref[phys,off,0,:]
                # mimic tl.dot bf16xf32? use float32 product sum
                d=(q[0].float()*k.float()[None,:]).sum(dim=1)
                return float(torch.clamp(d,min=0).sum().item()), [float(x) for x in torch.clamp(d,min=0).tolist()]
            seen=set()
            for c in diff[:8]:
                ia=int(a[c]); ib=int(b[c])
                ba, bb=ia//4, ib//4
                print(" col",c,"ours",ia,"blk",ba,"ref",ib,"blk",bb)
                for nm,blk in [("oursblk",ba),("refblk",bb)]:
                    if blk not in seen:
                        seen.add(blk); print("   ",nm,blk,"score",score(blk*4)[0], "heads",score(blk*4)[1])
            # continue to collect non-tie rows
            if torch.equal(torch.sort(a[a>=0]).values, torch.sort(b[b>=0]).values):
                continue
            print("  NON-SET-EQUAL ROW", r)

if __name__=="__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
