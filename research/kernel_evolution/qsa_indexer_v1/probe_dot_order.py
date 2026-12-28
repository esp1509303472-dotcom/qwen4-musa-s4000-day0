import os, sys, torch, types, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0"); os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
import qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.models.qwen4_exp.nvidia.indexer_qsa import _gemma_rmsnorm, apply_qsa_rope

@triton.jit
def dot_probe(k_ptr, q_ptr, out_ptr, BLOCK: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    cols=tl.arange(0,BLOCK)
    dims=tl.arange(0,D)
    nq=tl.arange(0,NQ)
    # k rows already contiguous [BLOCK,D]; q [D,NQ]
    keys=tl.load(k_ptr + cols[:,None]*D + dims[None,:])
    q=tl.load(q_ptr + dims[:,None]*NQ + nq[None,:])
    s=tl.dot(keys, q, out_dtype=tl.float32)
    tl.store(out_ptr + cols[:,None]*NQ + nq[None,:], s)

@triton.jit
def sum_probe(k_ptr, q_ptr, out_ptr, BLOCK: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    cols=tl.arange(0,BLOCK)
    dims=tl.arange(0,D)
    nq=tl.arange(0,NQ)
    keys=tl.load(k_ptr + cols[:,None]*D + dims[None,:]).to(tl.float32)
    q=tl.load(q_ptr + dims[:,None]*NQ + nq[None,:]).to(tl.float32)
    # out [BLOCK, NQ] = sum over dims keys[:,d]*q[d,nq]
    s=tl.sum(keys[:,:,None]*q[None,:,:], axis=1)
    tl.store(out_ptr + cols[:,None]*NQ + nq[None,:], s)

def main():
    torch.musa.set_device(0)
    s=T.make_setup(3,64,[66560]*64,seed=160)
    raw_base, comp_base=T.clone_caches(s)
    out_ref, raw_ref, comp_ref=T.run_reference(s, raw_base, comp_base)
    fs=s['fake']; r=150; req=50
    pqk=s['projected_qk'][:s['M'],:512].reshape(-1,4,128)
    q=_gemma_rmsnorm(pqk.reshape(-1,128), fs.q_layernorm).reshape_as(pqk)
    q=apply_qsa_rope(fs.rotary_emb, s['positions'], q).to(torch.bfloat16)
    # query layout [D,16]: q_offset*4+head; t=0 is row150 -> req*3+0
    qmat=torch.zeros((128,16),device='musa',dtype=torch.bfloat16)
    for h in range(4):
        qmat[:,h]=q[r,h,:]
    blk0=3637//64*64
    # gather 64 contiguous block keys? blocks columns blk0..blk0+63 across pages/offsets; use cols direct mapping from logical block->physical same as table
    cols=torch.arange(blk0,blk0+64,device='musa')
    krows=torch.empty((64,128),device='musa',dtype=torch.bfloat16)
    for i,c in enumerate(cols.tolist()):
        pg=c//136; off=c%136; phys=int(s['comp_bt'][req,pg].item()); krows[i]=comp_ref[phys,off,0,:]
    outd=torch.empty((64,16),device='musa',dtype=torch.float32)
    outs=torch.empty_like(outd)
    dot_probe[(1,)](krows,qmat,outd,BLOCK=64,D=128,NQ=16,num_warps=4)
    sum_probe[(1,)](krows,qmat,outs,BLOCK=64,D=128,NQ=16,num_warps=4)
    torch.musa.synchronize()
    for blk in [3637,6839]:
        i=blk-blk0
        print("blk",blk,"dot heads",outd[i,:4].tolist(),"sum heads",outs[i,:4].tolist())
        rd=torch.clamp(outd[i,:4],min=0); rs=torch.clamp(outs[i,:4],min=0)
        print("  sum heads seq", float(rd[0]+rd[1]+rd[2]+rd[3]), float(rs[0]+rs[1]+rs[2]+rs[3]))
        # torch ref
        kk=krows[i].float(); qq=q[r].float()
        d=(qq*kk[None,:]).sum(dim=1); print("  torch heads",torch.clamp(d,min=0).tolist())
if __name__=="__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
