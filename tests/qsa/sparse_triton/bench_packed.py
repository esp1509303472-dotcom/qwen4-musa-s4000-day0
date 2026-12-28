import os, sys, time, argparse
import torch
HERE=os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0,HERE)
from test_correct import make_inputs, metrics, OUTPUT_WIDTH
from qsa_packed_kv import (
    qsa_sparse_packed_attention, warmup_qsa_packed, is_qsa_packed_ready,
    _WARMED, _WORKSPACE,
)
from qsa_sparse_kv import qsa_sparse_attention, warmup_qsa_sparse
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

def sync(): torch.musa.synchronize()
def timed(fn,iters=30,warm=5):
    for _ in range(warm): fn()
    sync()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); sync(); return s.elapsed_time(e)/iters

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--q",type=int,default=3)
    ap.add_argument("--reqs",type=int,default=64)
    ap.add_argument("--seq",type=int,default=32768)
    ap.add_argument("--mixed",action="store_true")
    ap.add_argument("--page-size",type=int,default=544)
    ap.add_argument("--mode",choices=["random","correlated","dense"],default="correlated")
    ap.add_argument("--corr",type=float,default=0.8)
    ap.add_argument("--iters",type=int,default=20)
    ap.add_argument("--configs",type=str,default="32:8:2:1,32:4:2:1,64:8:2:1,64:4:2:1")
    ap.add_argument("--no-correct",action="store_true")
    ap.add_argument("--baseline",action="store_true")
    ap.add_argument("--per-row",action="store_true")
    ap.add_argument("--graph",action="store_true")
    ap.add_argument("--share-prefix",type=int,default=0)
    args=ap.parse_args()
    torch.musa.set_device(0)
    if args.mixed:
        seqs=[args.seq - (i*max(1,args.seq//19))%max(1,args.seq//3) for i in range(args.reqs)]
    else:
        seqs=[args.seq]*args.reqs
    t0=time.time()
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([args.q]*args.reqs,seqs,args.page_size,seed=123,mode=args.mode,corr=args.corr,return_cpu_meta=True)
    M=q.shape[0]; sync()
    print(f"setup q={args.q} reqs={args.reqs} M={M} seq={args.seq} mixed={args.mixed} page={args.page_size} mode={args.mode} blocks={k.shape[0]} mem={torch.musa.memory_allocated()/1e9:.2f}GB time={time.time()-t0:.2f}s",flush=True)
    out=torch.empty_like(q)
    if args.baseline:
        ref=torch.empty_like(q)
        fn=lambda: qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate)
        fn(); sync()
        ms=timed(fn,5,2)
        print(f"[reference] per-layer={ms:.4f} ms x10={ms*10:.3f} ms",flush=True)
        ref_eager=ref.clone(); sync()
    else:
        if not args.no_correct:
            ref=torch.empty_like(q)
            qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate)
            sync(); ref_eager=ref.clone()
        else:
            ref_eager=None
    for cfg in args.configs.split(","):
        bn,splits,nw,st=[int(x) for x in cfg.split(":")]
        try:
            _WARMED.clear()
            t0=time.time()
            if args.per_row:
                def fast():
                    qsa_sparse_attention(q,k,v,idx,bt,t2r,gate,out,num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True)
                warmup_qsa_sparse(M,4,1,256,device=str(q.device),num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True,page_size=args.page_size)
            else:
                def fast():
                    qsa_sparse_packed_attention(q,k,v,idx,bt,t2r,gate,out,row_group=args.q,num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True)
                warmup_qsa_packed(M,args.q,4,1,256,device=str(q.device),num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True,page_size=args.page_size)
            warm_s=time.time()-t0
            fast(); sync()
            msg=""
            if ref_eager is not None:
                m=metrics(out,ref_eager)
                msg=f" max={m['max_abs']:.2e} rel={m['rel_l2']:.2e} cos={m['cos']:.6f}"
            ms=timed(fast,args.iters,5)
            extra=""
            if not args.per_row:
                # report average union count from last workspace counts
                for ws in list(_WORKSPACE.values())[-1:]:
                    if isinstance(ws,dict) and "counts" in ws:
                        c=ws["counts"].cpu().float()
                        extra=f" union_blocks avg={c.mean().item():.0f} max={c.max().item():.0f}"
            print(f"[{'row' if args.per_row else 'pack'} bn{bn} s{splits} w{nw} st{st}] per-layer={ms:.4f} ms x10={ms*10:.3f} ms warm={warm_s:.1f}s{msg}{extra}",flush=True)
            if args.graph:
                fast(); sync(); eref=out.clone(); sync()
                g=torch.musa.MUSAGraph()
                with torch.musa.graph(g): fast()
                sync(); out.zero_(); sync()
                for _ in range(50): g.replay()
                sync()
                d=(out.float()-eref.float()).abs().max().item()
                ms_g=timed(lambda: g.replay(),50,5)
                print(f"  graph 50 replays ok diff={d:.2e} replay={ms_g:.4f} ms x10={ms_g*10:.3f} ms",flush=True)
                del g
        except Exception as ex:
            print(f"[cfg {cfg}] FAILED {type(ex).__name__}: {str(ex)[:200]}",flush=True)
    print(f"mem_end={torch.musa.memory_allocated()/1e9:.2f}GB",flush=True)

if __name__=="__main__": main()
