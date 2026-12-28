import ctypes, sys
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused
def sync(): torch.musa.synchronize()
def stream(): return int(torch.musa.current_stream().musa_stream)
INFO={
 20:(64,64,32,32,16,"64x64 bk32 t32 sp16"),
 21:(64,64,32,128,16,"64x64 bk32 t128 sp16"),
 22:(64,64,32,128,8,"64x64 bk32 t128 sp8"),
 23:(64,64,32,128,32,"64x64 bk32 t128 sp32"),
 24:(64,64,64,128,16,"64x64 bk64 t128 sp16"),
 25:(64,32,32,128,16,"64x32 bk32 t128 sp16"),
 26:(64,32,32,128,8,"64x32 bk32 t128 sp8"),
 27:(32,64,32,128,16,"32x64 bk32 t128 sp16"),
 28:(32,32,32,128,16,"32x32 bk32 t128 sp16"),
 29:(64,64,32,32,8,"64x64 bk32 t32 sp8"),
 30:(64,32,32,32,16,"64x32 bk32 t32 sp16"),
 31:(32,64,32,32,16,"32x64 bk32 t32 sp16"),
 32:(128,32,32,128,16,"128x32 bk32 t128 sp16"),
 33:(32,128,32,128,16,"32x128 bk32 t128 sp16"),
 34:(64,64,32,256,16,"64x64 bk32 t256 sp16"),
 35:(64,64,32,256,8,"64x64 bk32 t256 sp8"),
}
def repeated_in_graph_us(fn, reps=100, tries=3):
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
        e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync()
        ts.append(e0.elapsed_time(e1)*1000/reps)
    return min(ts)
def copy_us():
    x=torch.randn(16*1024*1024,dtype=torch.bfloat16,device='musa'); y=torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync()
    e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync()
    return e0.elapsed_time(e1)*1000/10
def main():
    torch.musa.set_device(0)
    lib=ctypes.CDLL('./libhc_down_fast.so')
    P,I=ctypes.c_void_p,ctypes.c_int
    lib.hc_down_fast_gemm_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]
    lib.hc_down_fast_epi_launch.argtypes=[I,I,P,P,P,I,I,I,I,I,P]
    for f in (lib.hc_down_fast_gemm_launch,lib.hc_down_fast_epi_launch):
        f.restype=I
    g=torch.Generator(device='cpu').manual_seed(0)
    W=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
    cfgs=[int(x) for x in sys.argv[1:]] or list(INFO.keys())
    for M in (64,192,256):
        gn=torch.Generator(device='cpu').manual_seed(M+1)
        X=torch.randn(M,8192,generator=gn).to(torch.bfloat16).musa()
        ref=torch.nn.functional.linear(X,W).float()
        lref=torch.nn.functional.silu(ref[:,:256]/4).to(torch.bfloat16)
        iref=ref[:,256:260].to(torch.bfloat16)
        print(f"=== M={M} copy={copy_us():.1f}us ===",flush=True)
        res=[]
        for cfg in cfgs:
            BM,BN,BK,TH,SP,name=INFO[cfg]
            Mpad=((M+BM-1)//BM)*BM; Npad=((272+BN-1)//BN)*BN
            part=torch.empty(SP*Mpad*Npad,dtype=torch.float32,device='musa')
            lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
            inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
            def gemm():
                rc=lib.hc_down_fast_gemm_launch(cfg,X.data_ptr(),W.data_ptr(),part.data_ptr(),M,272,Mpad,Npad,SP,stream()); assert rc==0,(cfg,rc)
            def epi():
                rc=lib.hc_down_fast_epi_launch(0,SP,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,Mpad,Npad,1,stream()); assert rc==0
            def both():
                gemm(); epi()
            lora.zero_(); inj.zero_(); gemm(); epi(); sync()
            d=(lora.float()-lref.float()).abs()
            exact=(lora==lref).float().mean().item()
            cos=torch.nn.functional.cosine_similarity(lora.float().flatten(),lref.float().flatten(),dim=0).item()
            idiff=(inj.float()-iref.float()).abs().max().item()
            ok=cos>0.9999 and idiff<2e-2
            gu=repeated_in_graph_us(gemm,50)
            eu=repeated_in_graph_us(epi,100)
            bu=repeated_in_graph_us(both,50)
            print(f"  cfg{cfg:2d} {name:22s} gemm={gu:6.2f} epi={eu:5.2f} both={bu:6.2f} maxabs={d.max().item():.2e} exact={exact:.4f} cos={cos:.7f} inj={idiff:.1e} ok={ok}",flush=True)
            res.append((bu,cfg,gu,eu,ok))
            del part,lora,inj
        if res:
            good=[r for r in res if r[4]]
            best=min(good or res)
            print(f"  BEST cfg{best[1]} {INFO[best[1]][5]}: total={best[0]:.2f}us (gemm={best[2]:.2f} epi={best[3]:.2f}) ok={best[4]}",flush=True)
        # epi variants sweep at best split
        SP = 16 if M!=192 else 8
        BM,BN=64,64
        Mpad=((M+BM-1)//BM)*BM; Npad=((272+BN-1)//BN)*BN
        part=torch.zeros(SP*Mpad*Npad,dtype=torch.float32,device='musa')
        lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
        inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
        for epid in range(6):
            def epi():
                rc=lib.hc_down_fast_epi_launch(epid,SP,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,Mpad,Npad,1,stream()); assert rc==0
            try: eu=repeated_in_graph_us(epi,100)
            except Exception as e: print("epi",epid,"fail",e); continue
            print(f"  epi{epid} sp={SP}: {eu:5.2f} us",flush=True)
        del X,part,lora,inj; torch.musa.empty_cache()
    print(f"END copy={copy_us():.1f}us",flush=True)
if __name__=='__main__': main()
