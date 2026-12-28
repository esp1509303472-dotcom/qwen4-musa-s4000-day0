"""Correctness + benchmark sweep for libhc_down_fast.so on GPU3."""
import ctypes, sys, time
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused

def sync(): torch.musa.synchronize()
def stream(): return int(torch.musa.current_stream().musa_stream)

CFG_INFO = {
    0:(64,64,8), 1:(64,64,4), 2:(64,64,16), 3:(64,64,8), 4:(64,64,16),
    5:(64,64,8), 6:(64,64,16), 7:(64,32,8), 8:(64,32,16), 9:(32,64,8),
    10:(32,64,16), 11:(128,64,8), 12:(128,64,16), 13:(64,128,8),
    14:(64,128,16), 15:(128,128,8), 16:(64,64,8),
}
NAMES = {0:"64x64x32 t128 2x2",1:"64x64x32 t128 sp4",2:"64x64x32 t128 sp16",
         3:"64x64x32 t128 sp16",4:"64x64x64 t128 sp16",5:"64x64x32 t256 4x2",
         6:"64x64x32 t256 4x2 sp16",7:"64x32x32 t128",8:"64x32x32 t128 sp16",
         9:"32x64x32 t128",10:"32x64x32 t128 sp16",11:"128x64x32 t256",
         12:"128x64x32 t256 sp16",13:"64x128x32 t256",14:"64x128x32 t256 sp16",
         15:"128x128x32 t256",16:"64x64x64 t256"}

def repeated_in_graph_us(fn, reps=100, tries=3):
    for _ in range(3): fn()
    sync()
    st = torch.musa.Stream(); st.wait_stream(torch.musa.current_stream())
    gp = torch.musa.MUSAGraph()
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
    lib.hc_down_fast_epi_launch.argtypes=[I,P,P,P,I,I,I,I,I,P]
    lib.hc_down_fast_launch.argtypes=[I,P,P,P,P,P,I,I,I,I,I,I,P]
    lib.hc_down_fast_gemm_launch.restype=I
    lib.hc_down_fast_epi_launch.restype=I
    lib.hc_down_fast_launch.restype=I

    g=torch.Generator(device='cpu').manual_seed(0)
    down_w=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
    old_lib=hc_fused._get_lib_wmma()
    old_lib.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]
    old_lib.hc_wmma_down_launch.restype=I

    cfgs=[int(x) for x in sys.argv[1:]] or list(CFG_INFO.keys())
    for M in (64,192,256):
        gn=torch.Generator(device='cpu').manual_seed(M+1)
        xn=torch.randn(M,8192,generator=gn).to(torch.bfloat16).musa()
        ref_down=torch.nn.functional.linear(xn, down_w)
        rl=ref_down[:, :256].contiguous()
        lora_ref=torch.nn.functional.silu(rl.float()/4).to(torch.bfloat16)
        inj_ref=ref_down[:, 256:260].contiguous()
        print(f"=== M={M} copy={copy_us():.1f}us ===", flush=True)
        # baseline old wmma for each split used by hc_fused
        for _ in range(2): pass
        # sweep configs
        results=[]
        for cfg in cfgs:
            BM,BN,SP=CFG_INFO[cfg]
            Mpad=((M+BM-1)//BM)*BM
            Npad=((272+BN-1)//BN)*BN
            part=torch.empty(SP*Mpad*Npad,dtype=torch.float32,device='musa')
            lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
            inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
            pp, lp, ip = part.data_ptr(), lora.data_ptr(), inj.data_ptr()
            xp, wp = xn.data_ptr(), down_w.data_ptr()
            def gemm():
                rc=lib.hc_down_fast_gemm_launch(cfg,xp,wp,pp,M,272,Mpad,Npad,SP,stream())
                assert rc==0,(cfg,rc)
            def epi():
                rc=lib.hc_down_fast_epi_launch(SP,pp,lp,ip,M,272,Mpad,Npad,1,stream())
                assert rc==0,(cfg,rc)
            def both():
                rc=lib.hc_down_fast_launch(cfg,xp,wp,pp,lp,ip,M,272,Mpad,Npad,1,SP,stream())
                assert rc==0,(cfg,rc)
            try:
                lora.zero_(); inj.zero_(); both(); sync()
            except Exception as e:
                print(f"cfg{cfg} FAIL {e}"); continue
            d=(lora.float()-lora_ref.float()).abs()
            exact=(lora==lora_ref).float().mean().item()
            cos=torch.nn.functional.cosine_similarity(lora.float().flatten(),lora_ref.float().flatten(),dim=0).item()
            dd=(inj.float()-inj_ref.float()).abs().max().item()
            ok = cos>0.9999 and dd<1e-2
            g_us=repeated_in_graph_us(gemm,50)
            e_us=repeated_in_graph_us(epi,100)
            b_us=repeated_in_graph_us(both,50)
            print(f"  cfg{cfg:2d} {NAMES[cfg]:24s} sp={SP:2d} Mpad={Mpad} Npad={Npad} "
                  f"gemm={g_us:6.2f} epi={e_us:5.2f} both={b_us:6.2f} us "
                  f"maxabs={d.max().item():.2e} exact={exact:.4f} cos={cos:.7f} inj={dd:.1e} ok={ok}", flush=True)
            results.append((b_us,cfg,g_us,e_us,ok))
            del part,lora,inj
        if results:
            best=min([r for r in results if r[4]] or results)
            print(f"  BEST cfg{best[1]} {NAMES[best[1]]}: total={best[0]:.2f}us (gemm={best[2]:.2f} epi={best[3]:.2f})", flush=True)
        # old current path for reference
        for SPold in ([16] if M==64 else ([8] if M==192 else [16])):
            part_old=hc_fused._get_workspaces(M, xn.device, SPold)['partial']
            lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
            inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
            def old():
                rc=old_lib.hc_wmma_down_launch(xn.data_ptr(),down_w.data_ptr(),part_old.data_ptr(),
                    lora.data_ptr(),inj.data_ptr(),M,272,1,SPold,stream())
                assert rc==0
            print(f"  OLD wmma sp={SPold}: {repeated_in_graph_us(old,50):.2f} us", flush=True)
        del xn; torch.musa.empty_cache()
    print(f"END copy={copy_us():.1f}us", flush=True)

if __name__=='__main__': main()
