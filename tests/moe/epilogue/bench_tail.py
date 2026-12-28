import os, sys, torch
os.environ.setdefault("OMP_NUM_THREADS","1"); torch.set_num_threads(1)
HERE=os.path.dirname(os.path.abspath(__file__))
TI="/workspace/qwen4_moe_plugin/track_i_shared_expert_1d"
for p in (HERE,TI):
    if p not in sys.path: sys.path.insert(0,p)
import wave6_epilogue_small as w6, track_i_small as ti
from layer_weights import LayerNonRoutedWeights, H
torch.musa.set_device(0)
lw=LayerNonRoutedWeights(rank=0, layer=0, device="musa")
gen=torch.Generator().manual_seed(11)

def cos64(a,b):
    af=a.detach().cpu().double().flatten(); bf=b.detach().cpu().double().flatten()
    return float((af*bf).sum()/(af.norm()*bf.norm()+1e-30))

def ulp(a,b):
    ai=a.contiguous().view(torch.int16).to(torch.int32); bi=b.contiguous().view(torch.int16).to(torch.int32)
    o=lambda x: torch.where(x<0,-32768-x,x)
    d=(o(ai)-o(bi)).abs()
    return int(d.max().item()), int((d!=0).sum().item())

def ev_time(fn, iters=200, warm=30):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1)/iters*1000.0

def graph_capture(fn):
    s=torch.musa.Stream(); s.wait_stream(torch.musa.current_stream())
    g=torch.musa.MUSAGraph()
    with torch.musa.stream(s):
        with torch.musa.graph(g): out=fn()
    torch.musa.current_stream().wait_stream(s)
    return g,out

def graph_time(g, reps=50, rounds=5):
    vals=[]
    for _ in range(rounds):
        torch.musa.synchronize()
        e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
        e0.record()
        for _ in range(reps): g.replay()
        e1.record(); torch.musa.synchronize()
        vals.append(e0.elapsed_time(e1)/reps*1000.0)
    return min(vals), sorted(vals)[len(vals)//2]

for M in (3,64,192,256):
    x=(torch.randn(M,H,generator=gen)*0.5).to(torch.bfloat16).musa().contiguous()
    act=(torch.randn(M,128,generator=gen)*0.5).to(torch.bfloat16).musa().contiguous()
    gate=(torch.randn(M,1,generator=gen)*2.0).to(torch.bfloat16).musa().contiguous().view(-1)
    routed=(torch.randn(M,H,generator=gen)*0.5).to(torch.bfloat16).musa().contiguous()
    sd_ref=torch.nn.functional.linear(act, lw.down)
    r_ref=routed.clone(); ti.epilogue(r_ref, sd_ref, gate)
    ra=routed.clone(); w6.epilogue_nobar(ra, sd_ref, gate)
    rb0=routed.clone(); w6.fused_down_epilogue(rb0, act, lw.down, gate)
    rb_1=routed.clone(); w6.fused_down_epilogue_variant(rb_1, act, lw.down, gate, 0)
    rb_2=routed.clone(); w6.fused_down_epilogue_variant(rb_2, act, lw.down, gate, 1)
    rb_3=routed.clone(); w6.fused_down_epilogue_variant(rb_3, act, lw.down, gate, 2)
    torch.musa.synchronize()
    print(f"M={M} A_exact={torch.equal(ra,r_ref)} B8x4_exact={torch.equal(rb0,r_ref)} "
          f"B4x8 umax/neq={ulp(rb_1,r_ref)} cos={cos64(rb_1,r_ref):.12f} "
          f"B8x8={ulp(rb_2,r_ref)} B4x4={ulp(rb_3,r_ref)} B8x4={ulp(rb0,r_ref)}")
    def mk(kind):
        if kind=="base":
            def f():
                sd=torch.nn.functional.linear(act, lw.down); r=routed.clone(); ti.epilogue(r,sd,gate); return r
        elif kind=="nobar":
            def f():
                sd=torch.nn.functional.linear(act, lw.down); r=routed.clone(); w6.epilogue_nobar(r,sd,gate); return r
        elif kind=="fused":
            def f():
                r=routed.clone(); w6.fused_down_epilogue(r,act,lw.down,gate); return r
        elif kind=="v0":
            def f():
                r=routed.clone(); w6.fused_down_epilogue_variant(r,act,lw.down,gate,0); return r
        elif kind=="v1":
            def f():
                r=routed.clone(); w6.fused_down_epilogue_variant(r,act,lw.down,gate,1); return r
        else:
            def f():
                r=routed.clone(); w6.fused_down_epilogue_variant(r,act,lw.down,gate,2); return r
        return f
    kinds=["base","nobar","fused","v0","v1","v2"]
    graphs={}
    for k in kinds:
        g,o=graph_capture(mk(k)); graphs[k]=g
        # 50 replay exactness
        ref_o=r_ref
        torch.musa.synchronize()
        eq=torch.equal(o, ref_o)
        print(f"  {k}: graph_out_eq_ref={eq}", end="")
    print()
    res={}
    for k in kinds:
        mn,med=graph_time(graphs[k]); res[k]=(mn,med)
    print("  graph50 min/med us:", " ".join(f"{k}={res[k][0]:.2f}/{res[k][1]:.2f}" for k in kinds))
    e={k:ev_time(mk(k)) for k in kinds}
    print("  eager us:", " ".join(f"{k}={e[k]:.2f}" for k in kinds))
print("DONE")
