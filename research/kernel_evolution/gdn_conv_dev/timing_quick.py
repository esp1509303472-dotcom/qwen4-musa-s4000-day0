import torch, sys
torch.set_num_threads(1)
sys.path.insert(0,'.')
import fast_conv1d, verify_bench as vb
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update as ref
def run(B,q,replays=100):
    x,cs0,w,csi,qsl,na,qmax,si=vb.make_spec(B,q,seed=1)
    kw=dict(conv_state_indices=csi,num_accepted_tokens=na,query_start_loc=qsl,max_query_len=qmax)
    lr=[cs0.clone() for _ in range(30)]; ln=[cs0.clone() for _ in range(30)]
    xr=x.clone(); xn=x.clone()
    nf=lambda a,b,c,**k: fast_conv1d.try_native_causal_conv1d_update(a,b,c,**k)
    for st in lr: ref(xr.clone(),st,w,**kw)
    for st in ln: nf(xn.clone(),st,w,**kw)
    torch.musa.synchronize()
    out={}
    for name,fn,xx,lay in (("ref",ref,xr,lr),("native",nf,xn,ln)):
        s=torch.musa.Stream(); s.wait_stream(torch.musa.current_stream())
        g=torch.musa.MUSAGraph()
        with torch.musa.stream(s):
            with torch.musa.graph(g):
                for st in lay: fn(xx,st,w,**kw)
        torch.musa.synchronize()
        for _ in range(5): g.replay()
        torch.musa.synchronize()
        ev0=torch.musa.Event(enable_timing=True); ev1=torch.musa.Event(enable_timing=True)
        ev0.record()
        for _ in range(replays): g.replay()
        ev1.record(); ev1.synchronize()
        ms=ev0.elapsed_time(ev1)/replays
        out[name]=ms
        print(f"[graph30 B{B} q{q} {name}] {ms:.4f} ms/step")
    print(f"[graph30 B{B} q{q}] delta_saved={out['ref']-out['native']:.4f} ms/step ({out['ref']/out['native']:.2f}x)")
for q in (1,3,4): run(64,q)
