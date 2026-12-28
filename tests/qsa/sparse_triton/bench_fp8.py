import os, sys, time, argparse, torch
HERE=os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0,HERE)
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_k_8bit_kv')
from vllm.triton_utils import tl, triton
import qsa_kv8bit as kv8
from test_correct import make_sparse_indices, metrics, OUTPUT_WIDTH, PACKED_WIDTH, COMPRESS_RATIO, BLOCK_TOPK, HEAD_DIM, NUM_Q_HEADS
from qsa_splitd import qsa_sparse_packed_splitd_attention, warmup_packed_splitd
from qsa_packed_kv import qsa_sparse_packed_attention, warmup_qsa_packed
from qsa_sparse_kv import qsa_sparse_attention, warmup_qsa_sparse
from qsa_splitd import qsa_sparse_packed_splitd_attention

@triton.jit
def enc_kernel(x_ptr,y_ptr,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(x_ptr+offs,mask=offs<n,other=0.0).to(tl.float32)
    y=kv8.fp32_to_e4m3(x,1.0)
    tl.store(y_ptr+offs,y,mask=offs<n)

def make_fp8_inputs(query_lens, seq_lens, page_size, seed=123, mode="correlated", corr=0.8, block_stride=None):
    num_reqs=len(seq_lens); M=sum(query_lens)
    max_seq=max(seq_lens)
    pages=[(L+page_size-1)//page_size for L in seq_lens]
    max_pages=max(pages); table_width=max(max_pages,1)
    num_blocks=sum(pages)
    dev="musa"
    kv_page_elems=512
    if block_stride is None: block_stride=page_size*kv_page_elems
    total=(num_blocks-1)*block_stride+page_size*kv_page_elems
    torch.manual_seed(seed)
    kv_u8=torch.empty(total,dtype=torch.uint8,device=dev)
    chunk=32*1024*1024
    tmp=torch.empty(chunk,dtype=torch.bfloat16,device=dev)
    for s in range(0,total,chunk):
        n=min(chunk,total-s)
        torch.manual_seed(seed+s)
        tmp[:n].normal_(0,1)
        enc_kernel[(triton.cdiv(n,1024),)](tmp,kv_u8[s:s+n],n,BLOCK=1024,num_warps=4)
    torch.musa.synchronize()
    cache_view=torch.as_strided(kv_u8,size=(num_blocks,page_size,1,kv_page_elems),
        stride=(block_stride,kv_page_elems,page_size*kv_page_elems,1))
    k_cache,v_cache=cache_view.split(HEAD_DIM,dim=-1)
    bt=torch.full((num_reqs,table_width),-1,dtype=torch.int32,device="cpu")
    nxt=0
    for r in range(num_reqs):
        p=pages[r]
        for j in range(p):
            bt[r,j]=nxt; nxt+=1
    t2r=torch.empty(M,dtype=torch.int32)
    lp=torch.empty(M,dtype=torch.int64)
    row=0
    for r in range(num_reqs):
        ql=query_lens[r]; L=seq_lens[r]
        for t in range(ql):
            t2r[row]=r; lp[row]=L-ql+t; row+=1
    torch.manual_seed(seed+17)
    q=torch.empty((M,NUM_Q_HEADS,HEAD_DIM),dtype=torch.bfloat16,device=dev); q.normal_(0,1)
    gate=torch.empty_like(q); gate.normal_(0,1)
    idx_cpu=make_sparse_indices(lp,torch.tensor(seq_lens,dtype=torch.int64),t2r,max_seq,mode=mode,corr=corr,seed=seed+100)
    idx=idx_cpu.to(dev); bt=bt.to(dev); t2r=t2r.to(dev)
    return q,k_cache,v_cache,bt,t2r,gate,idx,kv_u8

def sync(): torch.musa.synchronize()
def capt_time(fn,nr=30):
    fn(); sync(); g=None
    for a in range(4):
      try:
        g=torch.musa.MUSAGraph()
        with torch.musa.graph(g): fn()
        sync(); break
      except Exception as ex:
        print("capture fail",type(ex).__name__,str(ex)[:120]); g=None; sync(); time.sleep(0.2)
    if g is None: return None
    for _ in range(5): g.replay()
    sync(); s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True); s.record()
    for _ in range(nr): g.replay()
    e.record(); sync(); ms=s.elapsed_time(e)/nr; del g; return ms

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seq",type=int,default=32768)
    ap.add_argument("--page-size",type=int,default=544)
    ap.add_argument("--reqs",type=int,default=64)
    ap.add_argument("--q",type=int,default=3)
    ap.add_argument("--mode",default="correlated")
    ap.add_argument("--corr",type=float,default=0.8)
    ap.add_argument("--configs",default="32:2,64:4")
    ap.add_argument("--kernel",default="splitd")
    args=ap.parse_args()
    torch.musa.set_device(0)
    qlen=[args.q]*args.reqs; seqs=[args.seq]*args.reqs
    t0=time.time()
    q,k,v,bt,t2r,gate,idx,kv=make_fp8_inputs(qlen,seqs,args.page_size,seed=123,mode=args.mode,corr=args.corr)
    sync(); M=q.shape[0]
    print(f"setup fp8 q={args.q} reqs={args.reqs} M={M} seq={args.seq} page={args.page_size} mem={torch.musa.memory_allocated()/1e9:.2f}GB t={time.time()-t0:.1f}s",flush=True)
    out=torch.empty_like(q)
    for cfg in args.configs.split(","):
        bn,splits=[int(x) for x in cfg.split(":")]
        try:
            warmup_packed_splitd(M,args.q,4,1,256,device='musa:0',num_splits=splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True,page_size=args.page_size,sync=True,is_fp8=True)
            def fn(): qsa_sparse_packed_splitd_attention(q,k,v,idx,bt,t2r,gate,out,row_group=args.q,num_splits=splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True,k_scale=1.0,v_scale=1.0)
            for _ in range(5): fn()
            sync(); ms=capt_time(fn)
            print(f"[fp8 {args.kernel} bn{bn} s{splits} seq{args.seq} corr{args.corr}] graph {ms:.4f} ms/layer x10={ms*10:.3f} nan={bool(torch.isnan(out).any().item())}",flush=True)
        except Exception as ex:
            print(f"fp8 bn{bn} s{splits} FAIL {type(ex).__name__}: {str(ex)[:160]}",flush=True)
    print(f"mem_end={torch.musa.memory_allocated()/1e9:.2f}GB",flush=True)

if __name__=="__main__": main()
