import os,sys,ctypes,importlib.util,torch,torch_musa
HERE=os.path.dirname(os.path.abspath(__file__))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
hh=load("hh",os.path.join(HERE,"hc_fused.py"))
os.environ["QWEN4_HC_LANE_PACKED"]="1"
ty=load("ty","/workspace/qwen4_moe_plugin/track_y_hc_lanepacked/hc_fused.py")
torch.musa.set_device(0)
def stream(): return int(torch.musa.current_stream().musa_stream)
def sync(): torch.musa.synchronize()
def copy_us():
    x=torch.randn(16*1024*1024,dtype=torch.bfloat16,device='musa'); y=torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync(); e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync(); return e0.elapsed_time(e1)*1000/10
def gus(fn,reps=50,tries=5):
    for _ in range(3): fn()
    sync(); gp=torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        for _ in range(reps): fn()
    sync(); ts=[]
    for _ in range(tries):
        e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync(); ts.append(e0.elapsed_time(e1)*1000/reps)
    ts.sort(); return ts[len(ts)//2]
def eager(fn,iters=100):
    for _ in range(10): fn()
    sync(); e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): fn()
    e1.record(); sync(); return e0.elapsed_time(e1)*1000/iters
print(f"copy_us={copy_us():.1f}")
P,I,I64,F=ctypes.c_void_p,ctypes.c_int,ctypes.c_int64,ctypes.c_float
torch.manual_seed(0)
nw=(torch.randn(8192)*0.05).to(torch.bfloat16).musa()
dw=(torch.randn(272,8192)*0.02).to(torch.bfloat16).musa()
uw=(torch.randn(8192,256)*0.02).to(torch.bfloat16).musa()
hhL=hh._get_lib_large(); hhW=hh._get_lib_wmma()
hhW.hc_lane_gemm_only.argtypes=[I,P,P,P,I,I,P]; hhW.hc_lane_gemm_only.restype=I
hhW.hc_lane_epi_only.argtypes=[I,P,P,P,I,I,I,P]; hhW.hc_lane_epi_only.restype=I
hhL.hh_up_gate_launch.argtypes=[P,P,P,P,I,P]; hhL.hh_up_gate_launch.restype=I
print("M,variant,combine_us,down_gemm_us,down_epi_us,down_both_us,up_mm_us,gate_us,up_gate_fused_us,site_eager_us,site_graph20_us,site_graph50_us,site_ms80,copy_us")
for M in [3,4,64,192,256]:
    gi=torch.Generator().manual_seed(M+1)
    res=torch.randn(M,8192,generator=gi).to(torch.bfloat16).musa()
    blk=torch.randn(M,2048,generator=gi).to(torch.bfloat16).musa()
    inj=(torch.randn(M,4,generator=gi)*0.5).to(torch.bfloat16).musa()
    hidden=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    xn=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
    injo=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
    bi=torch.empty(M,2048,dtype=torch.bfloat16,device='musa')
    gate=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    for variant,mod in [("trackY",ty),("trackHH",hh)]:
        site=lambda mod=mod: mod.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
        te=eager(site,100); tg20=gus(site,20,5); tg50=gus(site,50,5)
        if variant=="trackY" or M<=8:
            print(f"{M},{variant},-,-,-,-,-,-,-,{te:.2f},{tg20:.2f},{tg50:.2f},{tg50*80/1000:.2f},{copy_us():.1f}",flush=True)
            continue
        sp=hh._select_splits(M)
        ws=hh._get_workspaces(M,res.device); part=ws['partial']
        def comb():
            rc=hhL.hc_large_combine_norm_launch(res.data_ptr(),blk.data_ptr(),inj.data_ptr(),4,nw.data_ptr(),hidden.data_ptr(),xn.data_ptr(),M,0,1e-6,stream()); assert rc==0
        comb(); sync()
        def gemm():
            rc=hhW.hc_lane_gemm_only(sp,xn.data_ptr(),dw.data_ptr(),part.data_ptr(),M,272,stream()); assert rc==0
        gemm(); sync()
        def epi():
            rc=hhW.hc_lane_epi_only(sp,part.data_ptr(),lora.data_ptr(),injo.data_ptr(),M,272,1,stream()); assert rc==0
        epi(); sync()
        def down():
            rc=hhW.hc_wmma_down_launch(xn.data_ptr(),dw.data_ptr(),part.data_ptr(),lora.data_ptr(),injo.data_ptr(),M,272,1,sp,stream()); assert rc==0
        down(); sync()
        upmm=lambda: torch.mm(lora,uw.t(),out=gate)
        def gatemix():
            rc=hhL.hc_large_gate_mix_launch(gate.data_ptr(),xn.data_ptr(),bi.data_ptr(),M,stream()); assert rc==0
        upmm(); gatemix(); sync()
        def upgf():
            rc=hhL.hh_up_gate_launch(lora.data_ptr(),uw.data_ptr(),xn.data_ptr(),bi.data_ptr(),M,stream()); assert rc==0
        upgf(); sync()
        tc=gus(comb,50,5); tgm=gus(gemm,50,5); tep=gus(epi,100,5); tdb=gus(down,50,5)
        tum=gus(upmm,50,5); tgt=gus(gatemix,100,5); tugf=gus(upgf,50,5)
        print(f"{M},{variant},{tc:.2f},{tgm:.2f},{tep:.2f},{tdb:.2f},{tum:.2f},{tgt:.2f},{tugf:.2f},{te:.2f},{tg20:.2f},{tg50:.2f},{tg50*80/1000:.2f},{copy_us():.1f}",flush=True)
    del res,blk,inj,hidden,xn,lora,injo,bi,gate; torch.musa.empty_cache()
