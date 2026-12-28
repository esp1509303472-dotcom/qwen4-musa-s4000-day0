import ctypes, torch, torch_musa, hashlib, os
torch.musa.set_device(0)
def stream(): return int(torch.musa.current_stream().musa_stream)
def gus(fn,reps,tries=3):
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
P,I=ctypes.c_void_p,ctypes.c_int
def load(path,names):
    l=ctypes.CDLL(path)
    l.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; l.hc_wmma_down_launch.restype=I
    if hasattr(l,'hc_lane_gemm_only'):
        l.hc_lane_gemm_only.argtypes=[I,P,P,P,I,I,P]; l.hc_lane_gemm_only.restype=I
        l.hc_lane_epi_only.argtypes=[I,P,P,P,I,I,I,P]; l.hc_lane_epi_only.restype=I
    return l
ref=ctypes.CDLL('./libhc_wmma_split_ref.so')
ref.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; ref.hc_wmma_down_launch.restype=I
new=ctypes.CDLL('./libhc_wmma_lane.so')
new.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; new.hc_wmma_down_launch.restype=I
new.hc_lane_gemm_only.argtypes=[I,P,P,P,I,I,P]; new.hc_lane_gemm_only.restype=I
new.hc_lane_epi_only.argtypes=[I,P,P,P,I,I,I,P]; new.hc_lane_epi_only.restype=I
print('libhc_wmma_lane.so size=%d sha256=%s' % (os.path.getsize('./libhc_wmma_lane.so'),
      hashlib.sha256(open('./libhc_wmma_lane.so','rb').read()).hexdigest()))
g=torch.Generator(device='cpu').manual_seed(0)
W=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
print('M , variant, down_both_100_us, down_ms80, gemm_us, epi_us, bitwise')
for M in [64,192,256]:
  sp=16 if M==64 else (8 if M==192 else 16)
  A=torch.randn(M,8192,generator=g).to(torch.bfloat16).musa()
  pref=torch.empty(sp*M*272,dtype=torch.float32,device='musa'); lref=torch.empty(M,256,dtype=torch.bfloat16,device='musa'); iref=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
  pnew=torch.empty_like(pref); lnew=torch.empty_like(lref); inew=torch.empty_like(iref)
  def rb(): assert ref.hc_wmma_down_launch(A.data_ptr(),W.data_ptr(),pref.data_ptr(),lref.data_ptr(),iref.data_ptr(),M,272,1,sp,stream())==0
  def nb(): assert new.hc_wmma_down_launch(A.data_ptr(),W.data_ptr(),pnew.data_ptr(),lnew.data_ptr(),inew.data_ptr(),M,272,1,sp,stream())==0
  def ng(): assert new.hc_lane_gemm_only(sp,A.data_ptr(),W.data_ptr(),pnew.data_ptr(),M,272,stream())==0
  def ne(): assert new.hc_lane_epi_only(sp,pnew.data_ptr(),lnew.data_ptr(),inew.data_ptr(),M,272,1,stream())==0
  rb(); nb(); torch.musa.synchronize()
  bit=torch.equal(pref,pnew) and torch.equal(lref,lnew) and torch.equal(iref,inew)
  tr=gus(rb,100); tn=gus(nb,100); tg=gus(ng,100); te=gus(ne,100)
  print(f'{M},ref,{tr:.2f},{tr*80/1000:.2f},-,-,{bit}')
  print(f'{M},lane,{tn:.2f},{tn*80/1000:.2f},{tg:.2f},{te:.2f},{bit}')
  del A,pref,pnew,lref,lnew,iref,inew; torch.musa.empty_cache()
