import os, sys, torch
os.environ["MUSA_VISIBLE_DEVICES"]="1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_z_qsa_topk")
torch.musa.set_device(0)
from qsa_score_wmma_ng import qsa_score_paged_decode_wmma
def ev(fn,n=10):
    for _ in range(3): fn()
    torch.musa.synchronize(); g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True); s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n
for page in [544,576]:
  ql=3; nr=64; tw=32; vis=16384; blocks=nr*tw
  torch.manual_seed(0)
  k=torch.randn((blocks,page,1,128),device='musa',dtype=torch.bfloat16)*0.5
  q=torch.randn((nr*ql,4,128),device='musa',dtype=torch.bfloat16)*0.3
  bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(nr,tw)
  v=torch.full((nr*ql,),vis,device='musa',dtype=torch.int32)
  lg=torch.empty((nr*ql,tw*page),device='musa',dtype=torch.float32)
  for tpb,th in [(1,256),(1,257),(1,384),(1,385)]:
    os.environ["QSA_WMMA_TPB"]=str(tpb); os.environ["QSA_WMMA_TH"]=str(th)
    try:
      t=ev(lambda: qsa_score_paged_decode_wmma(q,k,bt,v,lg,ql))
      # quick numeric check row0 first 64 cols
      cols=torch.arange(64,device='musa'); pg=cols//page; off=cols%page
      phys=bt[0].long().index_select(0,pg)
      keys=k[phys,off,0,:].float()
      ref=torch.relu(keys @ q[0].float().T).sum(dim=1)
      md=(lg[0,:64]-ref).abs().max().item()
      print(f"page={page} tpb={tpb} th={th}: {t:.4f} ms maxdiff64={md:.2e}", flush=True)
    except Exception as ex: print("FAIL",page,tpb,th,type(ex).__name__,str(ex)[:80])
  del k,q,bt,v,lg; torch.musa.empty_cache()
