import os, sys, time, argparse, math
import torch
HERE=os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0,HERE)
from test_correct import make_inputs, make_sparse_indices, metrics, PACKED_WIDTH, OUTPUT_WIDTH
from qsa_sparse_kv import qsa_sparse_attention, warmup_qsa_sparse, is_qsa_sparse_ready
from qsa_packed_kv import qsa_sparse_packed_attention, warmup_qsa_packed
from qsa_splitd import qsa_sparse_packed_splitd_attention, warmup_packed_splitd
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

torch.musa.set_device(0)
def sync(): torch.musa.synchronize()
def assert_ok(name,m,thr_cos=0.999):
    ok = (not m['nan']) and m['cos'] >= thr_cos
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max_abs={m['max_abs']:.4e} mean={m['mean_abs']:.4e} rel_l2={m['rel_l2']:.4e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
    return ok

def run_accuracy():
    print("=== ACCURACY vs native reference (bf16 KV) ===",flush=True)
    allok=True
    for page in [544,288]:
      for mode,corr in [("correlated",0.8),("random",0.0)]:
        for q_len in [1,3,4]:
          for L in [1500,3072,32768,66560]:
            reqs = 4 if L>=32768 else 8
            seqs=[max(q_len, L - (i*max(1,L//17))%max(1,L//4)) for i in range(reqs)]
            seqs[0]=L
            qlen=[q_len]*reqs
            q,k,v,bt,t2r,gate,idx,meta=make_inputs(qlen,seqs,page,seed=100+L+q_len+(0 if mode=="correlated" else 50),mode=mode,corr=corr,return_cpu_meta=True)
            M=q.shape[0]
            ref=torch.empty_like(q)
            qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate); sync()
            out=torch.empty_like(q)
            if q_len==1:
                splits,bn,nw,st=8,32,2,1
                warmup_qsa_sparse(M,4,1,256,device='musa:0',num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True,page_size=page,sync=True)
                qsa_sparse_attention(q,k,v,idx,bt,t2r,gate,out,num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True)
            else:
                splits,bn,nw,st=2,32,2,1
                warmup_packed_splitd(M,q_len,4,1,256,device='musa:0',num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True,page_size=page,sync=True)
                qsa_sparse_packed_splitd_attention(q,k,v,idx,bt,t2r,gate,out,row_group=q_len,num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True)
            sync()
            m=metrics(out,ref)
            nm=f"p{page} {mode} q{q_len} L{L} M{M}"
            ok=assert_ok(nm,m); allok=allok and ok
            del q,k,v,bt,t2r,gate,idx,meta,ref,out; torch.musa.empty_cache()
    print(f"ACCURACY_ALL_OK={allok}",flush=True)
    return allok

def run_prefill():
    print("=== PREFILL chunked (>2048 positions) ===",flush=True)
    allok=True
    cases=[
      ("prefill_mixed_p544",[512,512],[32768,3072],544),
      ("prefill_mixed_p288",[512,256],[32768,3072],288),
      ("prefill_m4096_p544",[4096],[66560],544),
    ]
    for name,qlens,seqs,page in cases:
      t0=time.time()
      q,k,v,bt,t2r,gate,idx,meta=make_inputs(qlens,seqs,page,seed=321,mode="correlated",corr=0.8,return_cpu_meta=True)
      M=q.shape[0]
      ref=torch.empty_like(q)
      qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,True,ref,output_gate=gate); sync()
      out=torch.empty_like(q)
      splits,bn,nw,st=1,32,2,1
      warmup_qsa_sparse(M,4,1,256,device='musa:0',num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True,page_size=page,sync=True)
      qsa_sparse_attention(q,k,v,idx,bt,t2r,gate,out,num_splits=splits,block_n=bn,num_warps=nw,num_stages=st,en_wmma=True); sync()
      m=metrics(out,ref)
      ok=assert_ok(f"{name} M{M} {time.time()-t0:.2f}s",m); allok=allok and ok
      del q,k,v,bt,t2r,gate,idx,meta,ref,out; torch.musa.empty_cache()
    print(f"PREFILL_ALL_OK={allok}",flush=True)
    return allok

def capt_time(fn,nr=50,check=None):
    fn(); sync(); g=None
    for att in range(4):
      try:
        g=torch.musa.MUSAGraph()
        with torch.musa.graph(g): fn()
        sync(); break
      except Exception as ex:
        print("capture fail",type(ex).__name__,str(ex)[:120],flush=True)
        g=None; sync(); time.sleep(0.3)
    if g is None: return None,None
    for _ in range(5): g.replay()
    sync(); s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(nr): g.replay()
    e.record(); sync(); ms=s.elapsed_time(e)/nr
    return ms,g

def run_graph():
    print("=== GRAPH capture + 50 mutated replays ===",flush=True)
    allok=True
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*64,[3072+ (i*7)%256 for i in range(64)],544,seed=77,mode="correlated",corr=0.8,return_cpu_meta=True)
    M=q.shape[0]; out=torch.empty_like(q)
    warmup_packed_splitd(M,3,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=544,sync=True)
    def fn(): qsa_sparse_packed_splitd_attention(q,k,v,idx,bt,t2r,gate,out,row_group=3,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
    ms,g=capt_time(fn,50)
    if g is None:
        print("  [FAIL] splitd graph capture",flush=True); return False
    for it in range(50):
        new_idx=make_sparse_indices(meta["logical_pos"],torch.tensor(meta["seq_lens"],dtype=torch.int64),meta["t2r_cpu"],max(meta["seq_lens"]),mode="random",seed=900+it)
        if it%3==0:
            cnt=new_idx[:,OUTPUT_WIDTH].clone(); new_idx[:,OUTPUT_WIDTH]=(cnt*(4+it%5)//9).clamp_min(0)
            col=bt[:,0].clone(); bt[:,0]=bt[:,1]; bt[:,1]=col
        idx.copy_(new_idx.to(idx.device))
        sync(); g.replay()
    sync()
    ref=torch.empty_like(q); qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate)
    fn(); sync(); eager=out.clone(); sync()
    out.zero_(); sync(); g.replay(); sync(); graph_out=out.clone()
    dg=(graph_out.float()-eager.float()).abs().max().item()
    mg=metrics(graph_out,ref)
    ok = dg==0.0 and mg['cos']>=0.999 and not mg['nan']
    print(f"  [{'PASS' if ok else 'FAIL'}] 50 mutated replays: graph_vs_eager={dg:.3e} graph_vs_ref rel_l2={mg['rel_l2']:.3e} cos={mg['cos']:.6f} max_abs={mg['max_abs']:.3e} replay_ms={ms:.4f} x10={ms*10:.3f}",flush=True)
    allok=allok and ok
    del g
    q1,k1,v1,bt1,t2r1,gate1,idx1,meta1=make_inputs([1]*64,[1500+(i*3)%128 for i in range(64)],544,seed=78,mode="correlated",corr=0.8,return_cpu_meta=True)
    M1=q1.shape[0]; out1=torch.empty_like(q1)
    warmup_qsa_sparse(M1,4,1,256,device='musa:0',num_splits=8,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=544,sync=True)
    def fn1(): qsa_sparse_attention(q1,k1,v1,idx1,bt1,t2r1,gate1,out1,num_splits=8,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
    ms1,g1=capt_time(fn1,50)
    if g1 is None:
        print("  [FAIL] per-row graph capture",flush=True); allok=False
    else:
        for it in range(50):
            new_idx=make_sparse_indices(meta1["logical_pos"],torch.tensor(meta1["seq_lens"],dtype=torch.int64),meta1["t2r_cpu"],max(meta1["seq_lens"]),mode="random",seed=1200+it)
            if it%4==0:
                new_idx[:,OUTPUT_WIDTH]=(new_idx[:,OUTPUT_WIDTH]*(it%7+1)//8).clamp_min(0)
            idx1.copy_(new_idx.to(idx1.device)); sync(); g1.replay()
        sync()
        ref1=torch.empty_like(q1); qsa_sparse_paged_attention(q1,k1,v1,idx1,bt1,t2r1,False,ref1,output_gate=gate1)
        fn1(); sync(); eager1=out1.clone(); sync(); out1.zero_(); sync(); g1.replay(); sync()
        dg1=(out1.float()-eager1.float()).abs().max().item(); m1=metrics(out1,ref1)
        ok1=dg1==0.0 and m1['cos']>=0.999
        print(f"  [{'PASS' if ok1 else 'FAIL'}] q1 50 mutated replays: graph_vs_eager={dg1:.3e} cos={m1['cos']:.6f} max_abs={m1['max_abs']:.3e} replay_ms={ms1:.4f} x10={ms1*10:.3f}",flush=True)
        allok=allok and ok1
        del g1
    print(f"GRAPH_ALL_OK={allok}",flush=True)
    return allok

def run_bench():
    print("=== BENCHMARKS (graph replay, 10 layers = per-layer*10) ===",flush=True)
    def bench_case(label,q,k,v,bt,t2r,gate,idx,out,fn_kind,q_len,num_splits,bn=32,page=544,is_fp8=False):
        if fn_kind=="splitd":
            warmup_packed_splitd(q.shape[0],q_len,4,1,256,device='musa:0',num_splits=num_splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True,is_fp8=is_fp8)
            def fn():
                if is_fp8:
                    qsa_sparse_packed_splitd_attention(q,k,v,idx,bt,t2r,gate,out,row_group=q_len,num_splits=num_splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True,k_scale=1.0,v_scale=1.0)
                else:
                    qsa_sparse_packed_splitd_attention(q,k,v,idx,bt,t2r,gate,out,row_group=q_len,num_splits=num_splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True)
        else:
            warmup_qsa_sparse(q.shape[0],4,1,256,device='musa:0',num_splits=num_splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True,is_fp8=is_fp8)
            def fn():
                if is_fp8:
                    qsa_sparse_attention(q,k,v,idx,bt,t2r,gate,out,num_splits=num_splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True,k_scale=1.0,v_scale=1.0)
                else:
                    qsa_sparse_attention(q,k,v,idx,bt,t2r,gate,out,num_splits=num_splits,block_n=bn,num_warps=2,num_stages=1,en_wmma=True)
        for _ in range(5): fn()
        sync(); ms,g=capt_time(fn,40)
        if g is None:
            print(f"  [FAIL] {label} capture",flush=True); return None
        print(f"  {label}: {ms:.4f} ms/layer  x10={ms*10:.3f} ms",flush=True)
        del g
        return ms
    for L,page in [(32768,544),(32768,288),(66560,544),(66560,288),(66560,576)]:
      for corr in [0.95,1.0,0.8]:
        if page==576 and corr!=0.95: continue
        q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*64,[L]*64,page,seed=123,mode="correlated",corr=corr,return_cpu_meta=True)
        out=torch.empty_like(q)
        bench_case(f"bf16 splitd L{L} p{page} corr{corr} q3 M192 qlen3 bn32 s2",q,k,v,bt,t2r,gate,idx,out,"splitd",3,2,32,page)
        del q,k,v,bt,t2r,gate,idx,meta,out; torch.musa.empty_cache()
    for ql in [1,3,4]:
        q,k,v,bt,t2r,gate,idx,meta=make_inputs([ql]*64,[1500]*64,544,seed=123,mode="correlated",corr=0.95,return_cpu_meta=True)
        out=torch.empty_like(q)
        if ql==1:
            bench_case(f"bf16 per-row L1500 p544 q1 M64 s8",q,k,v,bt,t2r,gate,idx,out,"row",1,8,32,544)
        else:
            bench_case(f"bf16 splitd L1500 p544 q{ql} M{ql*64} qlen{ql} bn32 s2",q,k,v,bt,t2r,gate,idx,out,"splitd",ql,2,32,544)
        del q,k,v,bt,t2r,gate,idx,meta,out; torch.musa.empty_cache()
    sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_b_fast_qsa')
    import qsa_shared_kv as skv
    for L in [1024,1500,2048]:
        q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*64,[L]*64,544,seed=123,mode="dense",return_cpu_meta=True)
        out=torch.empty_like(q); lp=meta["logical_pos"].to(q.device)
        skv.warmup_qsa_shared_kv(3,192,4,256,device='musa:0',num_splits=8,block_n=32,num_warps=2,num_stages=2,en_wmma=True,page_size=544,sync=True)
        def tb(): skv.qsa_shared_kv_attention(q,k,v,bt,lp,gate,out,q_len=3,num_splits=8,block_n=32,num_warps=2,num_stages=2,en_wmma=True)
        for _ in range(5): tb()
        sync(); ms,g=capt_time(tb,40)
        print(f"  TrackB shared-kv fast path L{L} q3 M192: {ms:.4f} ms/layer x10={ms*10:.3f} ms",flush=True)
        del g,q,k,v,bt,t2r,gate,idx,meta,out,lp; torch.musa.empty_cache()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--only",default="all")
    args=ap.parse_args()
    ok=True
    if args.only in ("all","acc"): ok = run_accuracy() and ok
    if args.only in ("all","prefill"): ok = run_prefill() and ok
    if args.only in ("all","graph"): ok = run_graph() and ok
    if args.only in ("all","bench"): run_bench()
    print(f"VALIDATE_ALL_OK={ok}",flush=True)
