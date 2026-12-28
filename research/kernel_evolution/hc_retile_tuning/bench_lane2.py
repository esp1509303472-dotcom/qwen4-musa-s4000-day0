import os,sys,ctypes,torch,torch_musa
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('QWEN4_HC_LANE_PACKED','1')
import hc_fused
torch.musa.set_device(0)
def stream(): return int(torch.musa.current_stream().musa_stream)
def sync(): torch.musa.synchronize()
def gus(fn,reps=50,tries=4):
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
P,I=ctypes.c_void_p,ctypes.c_int
ref=hc_fused._get_lib_wmma()
ref.hc_lane_gemm_only.argtypes=[I,P,P,P,I,I,P]; ref.hc_lane_gemm_only.restype=I
ref.hc_lane_epi_only.argtypes=[I,P,P,P,I,I,I,P]; ref.hc_lane_epi_only.restype=I
tune=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libhc_wmma_lane2_tune.so'))
tune.hh_tune_gemm.argtypes=[I,P,P,P,I,I,I,P]; tune.hh_tune_gemm.restype=I
tune.hh_tune_epi.argtypes=[I,P,P,P,P,I,I,I,P]; tune.hh_tune_epi.restype=I
tune.hh_tune_both.argtypes=[I,P,P,P,P,P,I,I,I,I,P]; tune.hh_tune_both.restype=I
torch.manual_seed(0)
dw=(torch.randn(272,8192)*0.02).to(torch.bfloat16).musa()
variants=[int(x) for x in sys.argv[1:]] if len(sys.argv)>1 else list(range(29))
Ms=[int(x) for x in os.environ.get('MS','64,192,256').split(',')]
for M in Ms:
    sp=16 if M<=64 else (8 if M<=192 else 16)
    gi=torch.Generator().manual_seed(M+1)
    A=torch.randn(M,8192,generator=gi).to(torch.bfloat16).musa()
    pref=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
    lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
    injo=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
    def rfn(): assert ref.hc_lane_gemm_only(sp,A.data_ptr(),dw.data_ptr(),pref.data_ptr(),M,272,stream())==0
    rfn(); sync()
    tr=gus(rfn,50,4)
    def repi(): assert ref.hc_lane_epi_only(sp,pref.data_ptr(),lora.data_ptr(),injo.data_ptr(),M,272,1,stream())==0
    repi(); sync()
    trb=tr+15.0
    print(f"=== M={M} sp={sp} REF gemm={tr:.2f}us ===",flush=True)
    res=[]
    for v in variants:
        p=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
        def fn():
            rc=tune.hh_tune_gemm(v,A.data_ptr(),dw.data_ptr(),p.data_ptr(),M,272,sp,stream()); assert rc==0,rc; return rc
        rc=fn(); sync()
        if rc!=0: print(f"  v{v:2d} FAIL rc={rc}",flush=True); continue
        eq=bool(torch.equal(p,pref))
        t=gus(fn,50,4)
        res.append((t,v,eq))
    res.sort()
    for t,v,eq in res[:16]:
        print(f"  v{v:2d} gemm={t:7.2f}us speedup={tr/t:.2f}x bitwise_partial={eq}",flush=True)
    # verify full both for top 4 bitwise variants and report
    print("  -- full (gemm+epi) for top bitwise --",flush=True)
    for t,v,eq in res[:8]:
        if not eq: continue
        p=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
        l2=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
        i2=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
        def bfn():
            rc=tune.hh_tune_both(v,A.data_ptr(),dw.data_ptr(),p.data_ptr(),l2.data_ptr(),i2.data_ptr(),M,272,1,sp,stream()); assert rc==0,rc; return rc
        bfn(); sync()
        # compare lora/inj against ref epi
        lref=torch.empty_like(l2); iref=torch.empty_like(i2)
        assert ref.hc_lane_epi_only(sp,pref.data_ptr(),lref.data_ptr(),iref.data_ptr(),M,272,1,stream())==0
        sync()
        eqs=torch.equal(l2,lref) and torch.equal(i2,iref) and torch.equal(p,pref)
        tb=gus(bfn,50,4)
        print(f"  v{v:2d} both={tb:7.2f}us bitwise_out={eqs}",flush=True)
    del A,pref,lora,injo; torch.musa.empty_cache()
