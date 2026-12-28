import os, sys, ctypes, time, json
import torch, torch_musa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QWEN4_HC_LANE_PACKED", "1")
import hc_fused
torch.musa.set_device(0)
def stream(): return int(torch.musa.current_stream().musa_stream)
def sync(): torch.musa.synchronize()
def copy_us():
    x=torch.randn(16*1024*1024,dtype=torch.bfloat16,device='musa'); y=torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync()
    e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync(); return e0.elapsed_time(e1)*1000/10
def graph_us(fn, reps=50, tries=5):
    for _ in range(3): fn()
    sync()
    gp=torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        for _ in range(reps): fn()
    sync()
    ts=[]
    for _ in range(tries):
        e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync()
        ts.append(e0.elapsed_time(e1)*1000/reps)
    ts.sort(); return ts[len(ts)//2]
def eager_us(fn, iters=100):
    for _ in range(10): fn()
    sync()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): fn()
    e1.record(); sync(); return e0.elapsed_time(e1)*1000/iters
torch.manual_seed(0)
nw=(torch.randn(8192,device='cpu')*0.05).to(torch.bfloat16).musa()
dw=(torch.randn(272,8192,device='cpu')*0.02).to(torch.bfloat16).musa()
dwo=dw[:256].contiguous()
uw=(torch.randn(8192,256,device='cpu')*0.02).to(torch.bfloat16).musa()
print(f"copy_us={copy_us():.1f}")
print("M,split,combine_norm,down_gemm,down_epi,down_both,up_gate,gate_mix,full_site_eager,full_site_graph,site_grid20,sum_parts,graph_exact")
for M in [3,4,64,192,256]:
    gi=torch.Generator().manual_seed(M+1)
    res=torch.randn(M,8192,generator=gi).to(torch.bfloat16).musa()
    blk=torch.randn(M,2048,generator=gi).to(torch.bfloat16).musa()
    inj=(torch.randn(M,4,generator=gi)*0.5).to(torch.bfloat16).musa()
    hidden=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    xn=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
    injo=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
    block_input=torch.empty(M,2048,dtype=torch.bfloat16,device='musa')
    gate=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    if M<=8:
        site_fn=lambda: hc_fused.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
        for _ in range(5): site_fn()
        sync()
        te=eager_us(site_fn,100); tg=graph_us(site_fn,50,5)
        # graph exact check
        outs=site_fn(); sync(); refs=[x.clone() for x in outs if x is not None]
        gp=torch.musa.MUSAGraph()
        with torch.musa.graph(gp): gout=site_fn()
        sync()
        for _ in range(50): gp.replay()
        sync()
        md=max((x.float()-y.float()).abs().max().item() for x,y in zip(gout,refs) if x is not None)
        print(f"{M},small,-,-,-,-,-,-,{te:.2f},{tg:.2f},-,{te:.2f},{md:.1e}",flush=True)
        continue
    sp=hc_fused._select_splits(M)
    ws=hc_fused._get_workspaces(M,res.device); part=ws['partial']
    lib_large=hc_fused._get_lib_large(); lib_w=hc_fused._get_lib_wmma()
    P,I=ctypes.c_void_p,ctypes.c_int
    if hasattr(lib_w,'hc_lane_gemm_only'):
        lib_w.hc_lane_gemm_only.argtypes=[I,P,P,P,I,I,P]; lib_w.hc_lane_gemm_only.restype=I
        lib_w.hc_lane_epi_only.argtypes=[I,P,P,P,I,I,I,P]; lib_w.hc_lane_epi_only.restype=I
    def combine():
        rc=lib_large.hc_large_combine_norm_launch(res.data_ptr(), blk.data_ptr(), inj.data_ptr(), 4,
            nw.data_ptr(), hidden.data_ptr(), xn.data_ptr(), M, 0, 1e-6, stream()); assert rc==0
    def comb_mix():
        rc=lib_large.hc_large_combine_norm_launch(res.data_ptr(), None, inj.data_ptr(), 4,
            nw.data_ptr(), hidden.data_ptr(), xn.data_ptr(), M, 1, 1e-6, stream()); assert rc==0
    # initialize xn/derived buffers
    combine(); sync()
    def down_gemm():
        rc=lib_w.hc_wmma_down_launch(xn.data_ptr(),dw.data_ptr(),part.data_ptr(),lora.data_ptr(),injo.data_ptr(),M,272,1,sp,stream()); assert rc==0
    # separate gemm/epi via optional symbols if present
    has_parts = hasattr(lib_w,'hc_lane_gemm_only')
    if has_parts:
        def gemm_only():
            rc=lib_w.hc_lane_gemm_only(sp,xn.data_ptr(),dw.data_ptr(),part.data_ptr(),M,272,stream()); assert rc==0
        def epi_only():
            rc=lib_w.hc_lane_epi_only(sp,part.data_ptr(),lora.data_ptr(),injo.data_ptr(),M,272,1,stream()); assert rc==0
    gemm_only if False else None
    down_gemm(); sync()
    up_fn=lambda: torch.mm(lora, uw.t(), out=gate)
    up_fn(); sync()
    def gate_mix():
        rc=lib_large.hc_large_gate_mix_launch(gate.data_ptr(), xn.data_ptr(), block_input.data_ptr(), M, stream()); assert rc==0
    gate_mix(); sync()
    tc=graph_us(combine,50,5)
    tcm=graph_us(comb_mix,50,5)
    if has_parts:
        tgm=graph_us(gemm_only,50,5); tep=graph_us(epi_only,100,5)
    else:
        tgm=-1; tep=-1
    tdb=graph_us(down_gemm,50,5)
    tu=graph_us(up_fn,50,5)
    tgt=graph_us(gate_mix,100,5)
    site_fn=lambda: hc_fused.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
    te=eager_us(site_fn,100); tg20=graph_us(site_fn,20,5)
    # site graph with 50 keyword: capture single site then replay 50? measure single graph clock via loop reps=50 as graph_us
    tg=graph_us(site_fn,50,5)
    outs=site_fn(); sync(); refs=[x.clone() for x in outs if x is not None]
    gp=torch.musa.MUSAGraph()
    with torch.musa.graph(gp): gout=site_fn()
    sync()
    for _ in range(50): gp.replay()
    sync()
    md=max((x.float()-y.float()).abs().max().item() for x,y in zip(gout,refs) if x is not None)
    print(f"{M},{sp},{tc:.2f},{tgm:.2f},{tep:.2f},{tdb:.2f},{tu:.2f},{tgt:.2f},{te:.2f},{tg:.2f},{tg20:.2f},{tc+tdb+tu+tgt:.2f},{md:.1e}",flush=True)
    print(f"  # comb_mix={tcm:.2f} down_both_ms80={tdb*80/1000:.2f} site_ms80={tg*80/1000:.2f}",flush=True)
    del res,blk,inj,hidden,xn,lora,injo,block_input,gate; torch.musa.empty_cache()
