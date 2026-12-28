import os, sys, importlib.util, ctypes
import torch, torch_musa
HERE = os.path.dirname(os.path.abspath(__file__))
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
os.environ["QWEN4_HC_LANE_PACKED"]="1"
hh = load_mod("hc_fused_hh", os.path.join(HERE, "hc_fused.py"))
ty = load_mod("hc_fused_ty", "/workspace/qwen4_moe_plugin/track_y_hc_lanepacked/hc_fused.py")
tr = load_mod("hc_fused_tr", "/workspace/qwen4_moe_plugin/track_y_hc_lanepacked/hc_fused_ref.py")
torch.musa.set_device(0)
def sync(): torch.musa.synchronize()
def stats(name, a, b):
    if a is None or b is None:
        assert a is None and b is None
        return True
    d=(a.float()-b.float()).abs()
    cos=torch.nn.functional.cosine_similarity(a.float().flatten(),b.float().flatten(),dim=0).item()
    exact=float((a==b).float().mean().item())
    ok=(d.max().item()==0.0 and cos>0.999999)
    print(f"  {name}: max_abs={d.max().item():.3e} cos={cos:.7f} exact={exact:.5f} ok={ok}")
    return ok
allbit=True; allok=True
torch.manual_seed(0)
nw=(torch.randn(8192)*0.05).to(torch.bfloat16).musa()
dw=(torch.randn(272,8192)*0.02).to(torch.bfloat16).musa()
dwo=dw[:256].contiguous()
uw=(torch.randn(8192,256)*0.02).to(torch.bfloat16).musa()
for M in [3,4,64,192,256]:
    gi=torch.Generator().manual_seed(M+1)
    res=torch.randn(M,8192,generator=gi).to(torch.bfloat16).musa()
    blk=torch.randn(M,2048,generator=gi).to(torch.bfloat16).musa()
    inj=(torch.randn(M,4,generator=gi)*0.5).to(torch.bfloat16).musa()
    buf=torch.randn(M,272,generator=gi).to(torch.bfloat16).musa()
    strided=buf[:,256:260]
    cases=[(True,True,inj),(False,False,inj),(True,False,inj if M<=8 else strided)]
    if M>8:
        cases.append((True,True,inj))
    for mc,uc,ij in cases:
        dwv=dw if uc else dwo
        bin_=blk if mc else None
        iarg=ij if mc else None
        a=hh.hc_fused_site(res,bin_,iarg,nw,dwv,uw,mode_combine=mc,use_combine=uc)
        b=ty.hc_fused_site(res,bin_,iarg,nw,dwv,uw,mode_combine=mc,use_combine=uc)
        c=tr.hc_fused_site(res,bin_,iarg,nw,dwv,uw,mode_combine=mc,use_combine=uc)
        ac=hh.hc_fused_site_cached(res,bin_,iarg,nw,dwv,uw,mode_combine=mc,use_combine=uc)
        bc=ty.hc_fused_site_cached(res,bin_,iarg,nw,dwv,uw,mode_combine=mc,use_combine=uc)
        sync()
        print(f"M={M} mc={mc} uc={uc} strided={ij is strided if mc else False}")
        for nm,x,y in zip(("hidden","xn","lora","inj","block"),a,b):
            if x is None and y is None: continue
            allok &= stats(nm+"_hh_vs_ty",x,y)
            if x is not None and y is not None:
                bit=torch.equal(x,y); allbit &= bit
                assert bit, f"not bitwise hh vs ty M={M} {nm}"
        for nm,x,y in zip(("hidden","xn","lora","inj","block"),a,c):
            if x is None or y is None: continue
            bit=torch.equal(x,y); allbit &= bit
            assert bit, f"not bitwise hh vs trackFref M={M} {nm}"
        for nm,x,y in zip(("hidden","xn","lora","inj","block"),ac,bc):
            if x is None or y is None: continue
            assert torch.equal(x,y), f"cached mismatch M={M} {nm}"
    if M>8:
        outs=hh.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True); sync()
        refs=tuple(x.clone() if x is not None else None for x in outs)
        gp=torch.musa.MUSAGraph()
        with torch.musa.graph(gp):
            gout=hh.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
        sync()
        for x in gout:
            if x is not None: x.zero_()
        for _ in range(50): gp.replay()
        sync()
        md=max((x.float()-y.float()).abs().max().item() for x,y in zip(gout,refs) if x is not None and y is not None)
        res.mul_(0.9); sync()
        ch=hh.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True); sync()
        for _ in range(50): gp.replay()
        sync()
        md2=max((x.float()-y.float()).abs().max().item() for x,y in zip(gout,ch) if x is not None and y is not None)
        res.div_(0.9); sync()
        print(f"  GRAPH M={M}: capture+50 maxdiff={md:.3e} changed_input={md2:.3e}")
        allbit &= (md==0.0 and md2==0.0)
    del res,blk,inj,buf; torch.musa.empty_cache()
# arbitrary large M full down output bitwise vs track_y lane (M>8)
print("=== arbitrary M vs track_y lane ===")
for M in [9,17,63,65,128,130,191,193,257,1024]:
    sp=16 if M<=64 else (8 if M<=192 else 16)
    A=torch.randn(M,8192).to(torch.bfloat16).musa()
    p1=torch.empty(sp*M*272,dtype=torch.float32,device='musa'); p2=torch.empty_like(p1)
    l1=torch.empty(M,256,dtype=torch.bfloat16,device='musa'); l2=torch.empty_like(l1)
    i1=torch.empty(M,4,dtype=torch.bfloat16,device='musa'); i2=torch.empty_like(i1)
    L=hh._get_lib_wmma(); R=ty._get_lib_wmma()
    P,I=ctypes.c_void_p,ctypes.c_int
    for lib in (L,R):
        lib.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; lib.hc_wmma_down_launch.restype=I
    assert L.hc_wmma_down_launch(A.data_ptr(),dw.data_ptr(),p1.data_ptr(),l1.data_ptr(),i1.data_ptr(),M,272,1,sp,hh._stream_ptr())==0
    assert R.hc_wmma_down_launch(A.data_ptr(),dw.data_ptr(),p2.data_ptr(),l2.data_ptr(),i2.data_ptr(),M,272,1,sp,ty._stream_ptr())==0
    sync()
    eq=torch.equal(p1,p2) and torch.equal(l1,l2) and torch.equal(i1,i2)
    print(f"  M={M} sp={sp} bitwise={eq}")
    allbit &= eq
    del A,p1,p2,l1,l2,i1,i2; torch.musa.empty_cache()
print("HH_FINAL_ALL_BITWISE_OK" if allbit else "HH_FINAL_DEVIATION", "stats_ok=",allok)
sys.exit(0 if allbit and allok else 1)
