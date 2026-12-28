import ctypes, torch, torch_musa
torch.musa.set_device(0)
lib = ctypes.CDLL('./libhc_wmma_split_ref.so')
P,I = ctypes.c_void_p, ctypes.c_int
lib.hc_wmma_down_gemm_only.argtypes=[I,P,P,P,I,I,P]; lib.hc_wmma_down_gemm_only.restype=I
lib.hc_wmma_down_epi_only.argtypes=[I,P,P,P,I,I,I,P]; lib.hc_wmma_down_epi_only.restype=I
lib.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; lib.hc_wmma_down_launch.restype=I
def stream(): return int(torch.musa.current_stream().musa_stream)
def gus(fn,reps=50,tries=5):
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
g = torch.Generator(device='cpu').manual_seed(0)
down_w=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
for M in [64,192,256]:
  splits = 16 if M<=64 else (8 if M<=192 else 16)
  A=torch.randn(M,8192,generator=g).to(torch.bfloat16).musa()
  part=torch.empty(splits*M*272,dtype=torch.float32,device='musa')
  lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
  inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
  def gemm():
    rc=lib.hc_wmma_down_gemm_only(splits,A.data_ptr(),down_w.data_ptr(),part.data_ptr(),M,272,stream()); assert rc==0
  def epi():
    rc=lib.hc_wmma_down_epi_only(splits,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,1,stream()); assert rc==0
  def both():
    rc=lib.hc_wmma_down_launch(A.data_ptr(),down_w.data_ptr(),part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,1,splits,stream()); assert rc==0
  gemm(); epi(); torch.musa.synchronize()
  print(f'M={M} sp={splits}: gemm={gus(gemm):.2f}us epi={gus(epi):.2f}us both={gus(both):.2f}us', flush=True)
