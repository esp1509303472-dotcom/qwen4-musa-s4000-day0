import ctypes, torch, torch_musa, sys
torch.musa.set_device(0)
def libload(path):
    l=ctypes.CDLL(path); P,I=ctypes.c_void_p,ctypes.c_int
    l.hc_wmma_down_gemm_only.argtypes=[I,P,P,P,I,I,P]; l.hc_wmma_down_gemm_only.restype=I
    l.hc_wmma_down_epi_only.argtypes=[I,P,P,P,I,I,I,P]; l.hc_wmma_down_epi_only.restype=I
    l.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; l.hc_wmma_down_launch.restype=I
    return l
ref=libload('./libhc_wmma_split_ref.so')
new=ctypes.CDLL('./libhc_down_lane.so'); P,I=ctypes.c_void_p,ctypes.c_int
new.hc_lane_gemm_only.argtypes=[I,P,P,P,I,I,I,P]; new.hc_lane_gemm_only.restype=I
new.hc_lane_epi_only.argtypes=[I,P,P,P,I,I,I,P]; new.hc_lane_epi_only.restype=I
new.hc_lane_down_launch.argtypes=[I,P,P,P,P,P,I,I,I,I,P]; new.hc_lane_down_launch.restype=I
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
g=torch.Generator(device='cpu').manual_seed(0)
W=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
variants=list(range(15))
Ms=[64,192,256]
for M in Ms:
  sp=16 if M==64 else (8 if M==192 else 16)
  A=torch.randn(M,8192,generator=g).to(torch.bfloat16).musa()
  lora_ref=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
  inj_ref=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
  part_ref=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
  def refgemm():
    rc=ref.hc_wmma_down_gemm_only(sp,A.data_ptr(),W.data_ptr(),part_ref.data_ptr(),M,272,stream()); assert rc==0
  def refepi():
    rc=ref.hc_wmma_down_epi_only(sp,part_ref.data_ptr(),lora_ref.data_ptr(),inj_ref.data_ptr(),M,272,1,stream()); assert rc==0
  refgemm(); refepi(); torch.musa.synchronize()
  t_ref_g=gus(refgemm); t_ref_e=gus(refepi)
  def refboth():
    rc=ref.hc_wmma_down_launch(A.data_ptr(),W.data_ptr(),part_ref.data_ptr(),lora_ref.data_ptr(),inj_ref.data_ptr(),M,272,1,sp,stream()); assert rc==0
  t_ref_b=gus(refboth)
  print(f"=== M={M} sp={sp} REF gemm={t_ref_g:.2f} epi={t_ref_e:.2f} both={t_ref_b:.2f} us",flush=True)
  for v in variants:
    lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
    inj=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
    part=torch.empty(sp*M*272,dtype=torch.float32,device='musa')
    def gemm():
      rc=new.hc_lane_gemm_only(v,A.data_ptr(),W.data_ptr(),part.data_ptr(),M,272,sp,stream()); return rc
    rc=gemm(); torch.musa.synchronize()
    if rc!=0:
      print(f"  v{v:2d} FAIL rc={rc}",flush=True); continue
    def epi():
      r=new.hc_lane_epi_only(sp,part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,1,stream()); assert r==0
    epi(); torch.musa.synchronize()
    pd=(part-part_ref).abs().max().item(); beq=bool(torch.equal(part,part_ref))
    leq=bool(torch.equal(lora,lora_ref)); ieq=bool(torch.equal(inj,inj_ref))
    # rel/cos full output
    diff=(lora.float()-lora_ref.float()).abs().max().item()
    tg=gus(gemm)
    def both():
      r=new.hc_lane_down_launch(v,A.data_ptr(),W.data_ptr(),part.data_ptr(),lora.data_ptr(),inj.data_ptr(),M,272,1,sp,stream()); assert r==0
    tb=gus(both)
    print(f"  v{v:2d} gemm={tg:7.2f} both={tb:7.2f} part_max={pd:.3g} bit={beq} lora_eq={leq} inj_eq={ieq} lora_max={diff:.3g}",flush=True)
