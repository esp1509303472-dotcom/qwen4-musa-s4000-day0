import ctypes, torch, torch_musa, sys
torch.musa.set_device(0)
def stream(): return int(torch.musa.current_stream().musa_stream)
def gus(fn,reps=40,tries=4):
    for _ in range(3): fn()
    torch.musa.synchronize()
    gp=torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        for _ in range(reps): fn()
    torch.musa.synchronize()
    ts=[]
    for _ in range(tries):
        e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1)*1000/reps)
    return min(ts)
ref=ctypes.CDLL('./libhc_wmma_split_ref.so'); P,I=ctypes.c_void_p,ctypes.c_int
ref.hc_wmma_down_gemm_only.argtypes=[I,P,P,P,I,I,P]; ref.hc_wmma_down_gemm_only.restype=I
new=ctypes.CDLL('./libhc_down_tune.so')
new.tune_gemm.argtypes=[I,P,P,P,I,I,I,P]; new.tune_gemm.restype=I
g=torch.Generator(device='cpu').manual_seed(0)
W=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
variants=[int(x) for x in sys.argv[1:]] if len(sys.argv)>1 else list(range(24))
for M in [64,192,256]:
  sp=16 if M==64 else (8 if M==192 else 16)
  A=torch.randn(M,8192,generator=g).to(torch.bfloat16).musa()
  pref=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
  def rfn(): assert ref.hc_wmma_down_gemm_only(sp,A.data_ptr(),W.data_ptr(),pref.data_ptr(),M,272,stream())==0
  rfn(); torch.musa.synchronize(); tr=gus(rfn)
  print(f'=== M={M} sp={sp} REF {tr:.2f}us',flush=True)
  res=[]
  for v in variants:
    p=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
    def fn():
      rc=new.tune_gemm(v,A.data_ptr(),W.data_ptr(),p.data_ptr(),M,272,sp,stream()); return rc
    rc=fn(); torch.musa.synchronize()
    if rc!=0:
      print(f'  v{v:2d} FAIL rc={rc}',flush=True); continue
    eq=bool(torch.equal(p,pref)); mx=(p-pref).abs().max().item()
    t=gus(fn)
    res.append((t,v))
    print(f'  v{v:2d} {t:7.2f}us  bit={eq} max={mx:.3g}',flush=True)
  res.sort()
  print('  BEST:', ' '.join(f'v{v}={t:.2f}' for t,v in res[:6]),flush=True)
