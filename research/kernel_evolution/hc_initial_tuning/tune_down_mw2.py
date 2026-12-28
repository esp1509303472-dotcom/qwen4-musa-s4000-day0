import ctypes, sys, time
import torch
def sync(): torch.musa.synchronize()
def stream(): return int(torch.musa.current_stream().musa_stream)
def copy_us():
    x=torch.randn(16*1024*1024,dtype=torch.bfloat16,device='musa'); y=torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync()
    e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync(); return e0.elapsed_time(e1)*1000/10
def wait_idle(max_s=60):
    t0=time.time()
    while time.time()-t0<max_s:
        if copy_us()<108.0: return True
        time.sleep(0.5)
    return False
INFO={100:(64,64,16),101:(64,64,8),102:(64,64,32),103:(64,64,16),104:(64,96,16),105:(64,96,8),106:(64,128,16),107:(64,128,8),108:(32,64,16),109:(32,64,8),110:(64,64,16),111:(64,96,16)}
DESC={100:"64x64 2x2w+L1 sp16",101:"64x64 2x2w+L1 sp8",102:"64x64 2x2w+L1 sp32",103:"64x64 2x2w+L2 sp16",104:"64x96 2x3w+L1 sp16",105:"64x96 2x3w+L1 sp8",106:"64x128 2x2w+L1 sp16",107:"64x128 2x2w+L1 sp8",108:"32x64 1x2w+L1 sp16",109:"32x64 1x2w+L1 sp8",110:"64x64 2x2w+L0 sp16",111:"64x96 2x3w+L0 sp16"}
def rep_graph(fn,reps=50,tries=5):
    for _ in range(3): fn()
    sync()
    st=torch.musa.Stream(); st.wait_stream(torch.musa.current_stream())
    gp=torch.musa.MUSAGraph()
    with torch.musa.stream(st):
        with torch.musa.graph(gp):
            for _ in range(reps): fn()
    torch.musa.current_stream().wait_stream(st); sync()
    ts=[]
    for _ in range(tries):
        e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync(); ts.append(e0.elapsed_time(e1)*1000/reps)
    return min(ts)
torch.musa.set_device(0)
lib=ctypes.CDLL('./libhc_down_mw2.so')
P,I=ctypes.c_void_p,ctypes.c_int
lib.hc_down_mw2_gemm_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]; lib.hc_down_mw2_gemm_launch.restype=I
lib.hc_down_mw2_epi_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]; lib.hc_down_mw2_epi_launch.restype=I
g=torch.Generator().manual_seed(0)
W=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
want=[int(x) for x in sys.argv[1:]] or list(INFO)
for M in (64,192,256):
    if not wait_idle(): print("NO_IDLE",flush=True)
    gn=torch.Generator().manual_seed(M+1)
    X=torch.randn(M,8192,generator=gn).to(torch.bfloat16).musa()
    ref=torch.nn.functional.linear(X,W).float(); lref=torch.nn.functional.silu(ref[:,:256]/4).to(torch.bfloat16)
    print(f"=== M={M} copy={copy_us():.1f}us ===",flush=True)
    res=[]
    for cfg in want:
        BM,BN,SP=INFO[cfg]
        Mpad=((M+BM-1)//BM)*BM; Npad=((272+BN-1)//BN)*BN
        part=torch.empty(SP*Mpad*Npad,dtype=torch.float32,device='musa')
        lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
        inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
        def gemm():
            rc=lib.hc_down_mw2_gemm_launch(cfg,X.data_ptr(),W.data_ptr(),part.data_ptr(),M,272,Mpad,Npad,SP,stream()); assert rc==0,(cfg,rc)
        def epifn():
            rc=lib.hc_down_mw2_epi_launch(SP,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,Mpad,Npad,1,stream()); assert rc==0
        lora.zero_(); inj.zero_(); gemm(); epifn(); sync()
        cos=torch.nn.functional.cosine_similarity(lora.float().flatten(),lref.float().flatten(),dim=0).item()
        exact=(lora==lref).float().mean().item()
        ok=cos>0.9999
        gu=rep_graph(gemm,50); eu=rep_graph(epifn,100); tu=rep_graph(lambda: (gemm(),epifn()),50)
        print(f"  cfg{cfg:2d} {DESC[cfg]:18s} gemm={gu:6.2f} epi={eu:5.2f} tot={tu:6.2f} cos={cos:.7f} exact={exact:.4f} ok={ok}",flush=True)
        res.append((tu,cfg,gu,eu,ok))
        del part,lora,inj
    best=min([r for r in res if r[4]] or res)
    print(f"  BEST cfg{best[1]} {DESC[best[1]]}: tot={best[0]:.2f} gemm={best[2]:.2f} epi={best[3]:.2f}",flush=True)
    del X; torch.musa.empty_cache()
