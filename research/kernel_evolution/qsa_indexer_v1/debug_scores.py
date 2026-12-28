import os, sys, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
import qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.models.qwen4_exp.nvidia.indexer_qsa import _gemma_rmsnorm, apply_qsa_rope
from vllm.models.qwen4_exp.common.qsa_cache import compressed_qsa_slot_mapping
import types

def main():
    torch.musa.set_device(0)
    s = T.make_setup(3, 64, [32768]*64, seed=168)
    raw_base, comp_base = T.clone_caches(s)
    out_ref, raw_ref, comp_ref = T.run_reference(s, raw_base, comp_base)
    T.reset_caches(s, raw_base, comp_base); s['out'].fill_(-7)
    out_dyn = T.run_dynamic_eager(s)
    # find mismatched rows
    for r in range(s['M']):
        a=out_dyn[r,:2051].cpu(); b=out_ref[r,:2051].cpu()
        if not torch.equal(a,b):
            diff=(a!=b).nonzero().flatten().tolist()
            print("row",r,"ndiff",len(diff),"cols",diff[:8])
            # compute q for row
            fs=s['fake']
            pqk=s['projected_qk'][r:r+1, :512].reshape(1,4,128)
            q=_gemma_rmsnorm(pqk.reshape(-1,128), fs.q_layernorm).reshape_as(pqk)
            q=apply_qsa_rope(fs.rotary_emb, s['positions'][r:r+1], q).to(torch.bfloat16)
            req=r//s['q_len']
            def score(col):
                blk=col//4
                pg=blk//136; off=blk%136
                phys=int(s['comp_bt'][req,pg].item())
                k=comp_ref[phys,off,0,:].float()
                # dot accumulate f32 similar
                d=(q[0].float()*k[None,:]).sum(dim=1)
                return float(torch.clamp(d,min=0).sum().item())
            for c in diff[:8]:
                ia=int(a[c]); ib=int(b[c])
                # score for block index ia//4 etc
                sa=score(ia) if ia>=0 else None; sb=score(ib) if ib>=0 else None
                print(f"  col{c} ours={ia} (blk {ia//4}, score {sa}) ref={ib} (blk {ib//4}, score {sb})")
            break
    print("done")

if __name__=="__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
