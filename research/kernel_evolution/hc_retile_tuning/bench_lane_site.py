import os, sys, torch, torch_musa
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_y_hc_lanepacked')
import hc_fused, hc_fused_ref
torch.musa.set_device(0)
def stream(): return int(torch.musa.current_stream().musa_stream)
def sync(): torch.musa.synchronize()
def gus(fn,reps,tries=3):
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
    return min(ts)
def eager(fn,iters=100):
    for _ in range(10): fn()
    sync()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): fn()
    e1.record(); sync()
    return e0.elapsed_time(e1)*1000/iters
g=torch.Generator(device='cpu').manual_seed(0)
nw=(torch.randn(8192,generator=g)*0.05).to(torch.bfloat16).musa()
dw=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
uw=(torch.randn(8192,256,generator=g)*0.02).to(torch.bfloat16).musa()
print("M,variant,down_g100_us,down_ms80,site_eager100_us,site_ms80,site_g20_us",flush=True)
for M in [64,192,256]:
  gi=torch.Generator(device='cpu').manual_seed(M+1)
  res=torch.randn(M,8192,generator=gi).to(torch.bfloat16).musa()
  blk=torch.randn(M,2048,generator=gi).to(torch.bfloat16).musa()
  inj=(torch.randn(M,4,generator=gi)*0.5).to(torch.bfloat16).musa()
  vals={}
  for nm,mod in [('ref',hc_fused_ref),('lane',hc_fused)]:
    ws=mod._get_workspaces(M,res.device); part=ws['partial']; sp=ws['splits']
    hidden=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    xn=torch.empty(M,8192,dtype=torch.bfloat16,device='musa')
    lora=torch.empty(M,256,dtype=torch.bfloat16,device='musa')
    injo=torch.empty(M,4,dtype=torch.bfloat16,device='musa')
    lib_large=mod._get_lib_large(); lib_w=mod._get_lib_wmma()
    rc=lib_large.hc_large_combine_norm_launch(res.data_ptr(), blk.data_ptr(), inj.data_ptr(), 4,
        nw.data_ptr(), hidden.data_ptr(), xn.data_ptr(), M, 0, 1e-6, stream()); assert rc==0
    def down():
      rc=lib_w.hc_wmma_down_launch(xn.data_ptr(),dw.data_ptr(),part.data_ptr(),lora.data_ptr(),injo.data_ptr(),M,272,1,sp,stream()); assert rc==0
    def site():
      return mod.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
    down(); site(); sync()
    td=gus(down,100,3)
    te=eager(site,100)
    tg=gus(site,20,3)
    vals[nm]=(td,te,tg)
    print(f"{M},{nm},{td:.2f},{td*80/1000:.2f},{te:.2f},{te*80/1000:.2f},{tg:.2f}",flush=True)
  a=hc_fused_ref.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
  b=hc_fused.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True); sync()
  eq=all((x is None and y is None) or torch.equal(x,y) for x,y in zip(a,b))
  print(f"{M},bitwise_eq,{eq},down_speedup={vals['ref'][0]/vals['lane'][0]:.2f}x,site_eager_speedup={vals['ref'][1]/vals['lane'][1]:.2f}x,site_g20_speedup={vals['ref'][2]/vals['lane'][2]:.2f}x",flush=True)
  print(f"{M},workspace_mb={hc_fused.workspace_bytes(M)/1e6:.2f},internal_mb={hc_fused.internal_bytes(M)/1e6:.2f},alloc_mb={torch.musa.memory_allocated()/1e6:.1f}",flush=True)
  del res,blk,inj; torch.musa.empty_cache()
print("DONE",flush=True)
