import ctypes, sys
import torch
def sync(): torch.musa.synchronize()
def stream(): return int(torch.musa.current_stream().musa_stream)
INFO={40:(64,64,16,"64x64 t128 sp16 dir"),
41:(64,64,8,"64x64 t128 sp8 dir"),42:(64,64,32,"64x64 t128 sp32 dir"),
43:(32,64,16,"32x64 t128 sp16 dir"),44:(32,64,8,"32x64 t128 sp8 dir"),
45:(64,32,16,"64x32 t128 sp16 dir"),46:(64,32,8,"64x32 t128 sp8 dir"),
47:(32,32,16,"32x32 t128 sp16 dir"),48:(32,32,8,"32x32 t128 sp8 dir"),
49:(64,64,16,"64x64 t128 sp16 shst"),50:(32,64,24,"32x64 t128 sp24 dir"),
51:(32,64,12,"32x64 t128 sp12 dir")}
def rep(fn,reps=50,tries=3):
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
def copy_us():
    x=torch.randn(16*1024*1024,dtype=torch.bfloat16,device='musa'); y=torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync()
    e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync(); return e0.elapsed_time(e1)*1000/10
torch.musa.set_device(0)
lib=ctypes.CDLL('./libhc_down_pipe.so')
P,I=ctypes.c_void_p,ctypes.c_int
lib.hc_down_pipe_gemm_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]
lib.hc_down_pipe_epi_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]
lib.hc_down_pipe_gemm_launch.restype=I; lib.hc_down_pipe_epi_launch.restype=I
g=torch.Generator().manual_seed(0)
W=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
cfgs=[int(x) for x in sys.argv[1:]] or list(INFO)
for M in (64,192,256):
    gn=torch.Generator().manual_seed(M+1)
    X=torch.randn(M,8192,generator=gn).to(torch.bfloat16).musa()
    ref=torch.nn.functional.linear(X,W).float()
    lref=torch.nn.functional.silu(ref[:,:256]/4).to(torch.bfloat16)
    iref=ref[:,256:260].to(torch.bfloat16)
    print(f"=== M={M} copy={copy_us():.1f}us ===",flush=True)
    res=[]
    for cfg in cfgs:
        BM,BN,SP,name=INFO[cfg]
        Mpad=((M+BM-1)//BM)*BM; Npad=((272+BN-1)//BN)*BN
        part=torch.empty(SP*Mpad*Npad,dtype=torch.float32,device='musa')
        lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
        inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
        def gemm():
            rc=lib.hc_down_pipe_gemm_launch(cfg,X.data_ptr(),W.data_ptr(),part.data_ptr(),M,272,Mpad,Npad,SP,stream()); assert rc==0,(cfg,rc)
        def epi():
            rc=lib.hc_down_pipe_epi_launch(SP,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,Mpad,Npad,1,stream()); assert rc==0
        lora.zero_(); inj.zero_(); gemm(); epi(); sync()
        d=(lora.float()-lref.float()).abs(); exact=(lora==lref).float().mean().item()
        cos=torch.nn.functional.cosine_similarity(lora.float().flatten(),lref.float().flatten(),dim=0).item()
        idiff=(inj.float()-iref.float()).abs().max().item()
        ok=cos>0.9999 and idiff<2e-2
        gu=rep(gemm,50); eu=rep(epi,100); bu=rep(lambda:(gemm(),epi()),50)
        print(f"  cfg{cfg} {name:22s} gemm={gu:6.2f} epi={eu:5.2f} both={bu:6.2f} maxabs={d.max().item():.2e} exact={exact:.4f} cos={cos:.7f} inj={idiff:.1e} ok={ok}",flush=True)
        res.append((bu,cfg,gu,eu,ok))
        del part,lora,inj
    best=min([r for r in res if r[4]] or res)
    print(f"  BEST cfg{best[1]} {INFO[best[1]][3]}: total={best[0]:.2f} (gemm={best[2]:.2f} epi={best[3]:.2f}) ok={best[4]}",flush=True)
    del X; torch.musa.empty_cache()
print(f"END copy={copy_us():.1f}us",flush=True)
