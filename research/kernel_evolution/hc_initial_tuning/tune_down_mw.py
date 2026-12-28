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
INFO={80:(64,64,16),81:(64,64,8),82:(64,64,32),
 83:(64,64,16),84:(64,64,8),
 85:(64,128,16),86:(64,128,8),87:(64,128,16),88:(64,128,8),
 89:(128,64,8),90:(128,64,16),
 91:(64,32,16),92:(64,32,8),
 93:(64,96,16),94:(64,96,8),95:(64,96,32),
 96:(32,96,16),97:(32,96,8),
}
DESC={80:"64x64 2x2w sp16",81:"64x64 2x2w sp8",82:"64x64 2x2w sp32",
 83:"64x64 1x2w sp16",84:"64x64 1x2w sp8",
 85:"64x128 2x2w sp16",86:"64x128 2x2w sp8",87:"64x128 2x4w sp16",88:"64x128 2x4w sp8",
 89:"128x64 2x2w sp8",90:"128x64 2x2w sp16",
 91:"64x32 2x1w sp16",92:"64x32 2x1w sp8",
 93:"64x96 2x3w sp16",94:"64x96 2x3w sp8",95:"64x96 2x3w sp32",
 96:"32x96 1x3w sp16",97:"32x96 1x3w sp8",
 98:"128x96 4x3w sp8",99:"128x96 4x3w sp16"}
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
lib=ctypes.CDLL('./libhc_down_mw.so')
P,I=ctypes.c_void_p,ctypes.c_int
lib.hc_down_mw_gemm_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]; lib.hc_down_mw_gemm_launch.restype=I
lib.hc_down_mw_epi_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]; lib.hc_down_mw_epi_launch.restype=I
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
            rc=lib.hc_down_mw_gemm_launch(cfg,X.data_ptr(),W.data_ptr(),part.data_ptr(),M,272,Mpad,Npad,SP,stream()); assert rc==0,(cfg,rc)
        def epifn():
            rc=lib.hc_down_mw_epi_launch(SP,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,Mpad,Npad,1,stream()); assert rc==0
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
