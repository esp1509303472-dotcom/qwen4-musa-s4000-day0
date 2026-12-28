import os, sys, torch, torch_musa
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_y_hc_lanepacked')
import hc_fused, hc_fused_ref
torch.musa.set_device(0)
def sync(): torch.musa.synchronize()
def stats(name,a,b):
    if a is None or b is None:
        assert a is None and b is None; return True
    d=(a.float()-b.float()).abs()
    cos=torch.nn.functional.cosine_similarity(a.float().flatten(),b.float().flatten(),dim=0).item()
    exact=float((a==b).float().mean().item())
    ok=cos>0.999999
    print(f'  {name}: max_abs={d.max().item():.3e} cos={cos:.7f} exact={exact:.5f} ok={ok}')
    return ok
g=torch.Generator(device='cpu').manual_seed(0)
nw=(torch.randn(8192,generator=g)*0.05).to(torch.bfloat16).musa()
dw=(torch.randn(272,8192,generator=g)*0.02).to(torch.bfloat16).musa()
dwo=dw[:256].contiguous()
uw=(torch.randn(8192,256,generator=g)*0.02).to(torch.bfloat16).musa()
allok=True; allbit=True
for M in [3,8,64,192,256]:
  gi=torch.Generator(device='cpu').manual_seed(M+1)
  res=torch.randn(M,8192,generator=gi).to(torch.bfloat16).musa()
  blk=torch.randn(M,2048,generator=gi).to(torch.bfloat16).musa()
  inj=(torch.randn(M,4,generator=gi)*0.5).to(torch.bfloat16).musa()
  # strided injection variant buffer
  buf=torch.randn(M,272,generator=gi).to(torch.bfloat16).musa()
  strided=buf[:,256:260]
  cases=[(True,True,inj),(False,False,inj),(True,False,strided if M>8 else inj)]
  if M>8:
    cases.append((True,True,None if False else inj))
  for mode_combine,use_combine,inj_in in cases:
    dwv=dw if use_combine else dwo
    blk_in=blk if mode_combine else None
    inj_arg=inj_in if mode_combine else None
    a=hc_fused.hc_fused_site(res,blk_in,inj_arg,nw,dwv,uw,mode_combine=mode_combine,use_combine=use_combine)
    b=hc_fused_ref.hc_fused_site(res,blk_in,inj_arg,nw,dwv,uw,mode_combine=mode_combine,use_combine=use_combine)
    ac=hc_fused.hc_fused_site_cached(res,blk_in,inj_arg,nw,dwv,uw,mode_combine=mode_combine,use_combine=use_combine)
    bc=hc_fused_ref.hc_fused_site_cached(res,blk_in,inj_arg,nw,dwv,uw,mode_combine=mode_combine,use_combine=use_combine)
    sync()
    print(f'M={M} mc={mode_combine} uc={use_combine} strided={inj_in is strided if mode_combine else False}')
    for nm,x,y in zip(("hidden","xn","lora","inj","block"),a,b):
      if nm=="hidden" and not mode_combine: continue
      if nm=="inj" and not use_combine: continue
      bit=torch.equal(x,y)
      allbit &= bit
      allok &= stats(nm+"_lane_vs_ref",x,y)
      assert bit, f'not bitwise equal {M} {nm}'
    for nm,x,y in zip(("hidden","xn","lora","inj","block"),ac,bc):
      if x is None or y is None: continue
      assert torch.equal(x,y), f'cached mismatch {M} {nm}'
  # graph capture + 50 replays mutated inputs (M>8)
  if M>8:
    outs=hc_fused.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True); sync()
    refs=tuple(x.clone() if x is not None else None for x in outs)
    gp=torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
      g_out=hc_fused.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True)
    sync()
    for x in g_out:
      if x is not None: x.zero_()
    for _ in range(50): gp.replay()
    sync()
    md=max((x.float()-y.float()).abs().max().item() for x,y in zip(g_out,refs) if x is not None and y is not None)
    res.mul_(0.9); sync()
    eager_ch=hc_fused.hc_fused_site_cached(res,blk,inj,nw,dw,uw,mode_combine=True,use_combine=True); sync()
    for _ in range(50): gp.replay()
    sync()
    md2=max((x.float()-y.float()).abs().max().item() for x,y in zip(g_out,eager_ch) if x is not None and y is not None)
    res.div_(0.9); sync()
    print(f'  GRAPH M={M}: capture+50 maxdiff={md:.3e} changed_input={md2:.3e}')
    allbit &= (md==0.0 and md2==0.0)
  del res,blk,inj,buf; torch.musa.empty_cache()
print('LANE_SITE_ALL_BITWISE_OK' if allbit else 'LANE_SITE_DEVIATION', 'stats_ok=',allok)
sys.exit(0 if allbit and allok else 1)
