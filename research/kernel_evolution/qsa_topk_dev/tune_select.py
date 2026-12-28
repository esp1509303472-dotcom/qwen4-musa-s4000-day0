import os, sys, torch, triton
os.environ["MUSA_VISIBLE_DEVICES"]="1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_z_qsa_topk")
torch.musa.set_device(0)
import qsa_topk_fast as Q
def graph_ev(fn, n=25, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

M,K,vis=192,17408,16384
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
v=torch.full((M,),vis,device='musa',dtype=torch.int32)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
Q.qsa_select_blocks_fast(logits,v,out); torch.musa.synchronize()
ws=Q.get_workspace(logits.device,M,1024)
print("workspace keys",[(k,v.shape) for k,v in ws.items()], flush=True)
# breakdown with default
t1=graph_ev(lambda: Q.qsa_select_sample_collect_kernel[(M,)](logits,v,ws['cand'],ws['cnt'],ws['fail'],logits.stride(0),v.stride(0),KMAX=16384,TOPK=512,CAP=1024,SAMPLE=2048,TARGET=720,BITS=16,CHUNK=1024,SHORT_VIS=512,num_warps=4,num_stages=1))
t2=graph_ev(lambda: Q.qsa_select_fallback_refine_kernel[(M,)](logits,v,ws['fail'],ws['cand'],ws['cnt'],logits.stride(0),v.stride(0),KMAX=16384,TOPK=512,CAP=1024,BLOCK_COLS=1024,CHUNK=1024,num_warps=4,num_stages=1))
t3=graph_ev(lambda: Q.qsa_select_sort_out_kernel[(M,)](ws['cand'],ws['cnt'],v,out,v.stride(0),out.stride(0),CAP=1024,TOPK=512,num_warps=4,num_stages=1))
print(f"default breakdown: sample_collect={t1:.4f} fallback={t2:.4f} sort={t3:.4f} sum={t1+t2+t3:.4f}", flush=True)
# tune sample_collect configs
for sample,bits,target,chunk,nw in [
    (1024,12,720,1024,4),(1024,16,720,1024,4),(2048,12,720,1024,4),(2048,16,720,1024,4),
    (2048,16,720,2048,4),(2048,16,640,1024,4),(2048,16,800,1024,4),(1024,12,720,2048,4),
    (2048,16,720,1024,8),(2048,16,720,1024,2),
]:
    try:
        def fn():
            Q.qsa_select_sample_collect_kernel[(M,)](logits,v,ws['cand'],ws['cnt'],ws['fail'],logits.stride(0),v.stride(0),KMAX=16384,TOPK=512,CAP=1024,SAMPLE=sample,TARGET=target,BITS=bits,CHUNK=chunk,SHORT_VIS=512,num_warps=nw,num_stages=1)
        t=graph_ev(fn,n=15)
        fn(); torch.musa.synchronize()
        fails=int(ws['fail'].sum()); cnts=ws['cnt']
        print(f"sample={sample} bits={bits} target={target} chunk={chunk} nw={nw}: {t:.4f} fails={fails} cnt_min/max={int(cnts.min())}/{int(cnts.max())}", flush=True)
    except Exception as ex:
        print(f"sample={sample} bits={bits} target={target} chunk={chunk} nw={nw}: FAIL {type(ex).__name__} {str(ex)[:90]}", flush=True)
for cap,nw in [(1024,4),(1024,8),(1024,2),(1024,1)]:
    try:
        t=graph_ev(lambda: Q.qsa_select_sort_out_kernel[(M,)](ws['cand'],ws['cnt'],v,out,v.stride(0),out.stride(0),CAP=cap,TOPK=512,num_warps=nw,num_stages=1))
        print(f"sort cap={cap} nw={nw}: {t:.4f}", flush=True)
    except Exception as ex: print("FAIL sort",cap,nw,type(ex).__name__,str(ex)[:80])
