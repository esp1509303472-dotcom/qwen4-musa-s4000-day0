import os,sys,torch
os.environ["MUSA_VISIBLE_DEVICES"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_z_qsa_topk"); torch.musa.set_device(0)
from qsa_topk_fast import qsa_select_blocks_fast, get_workspace, _WORKSPACES
import qsa_topk_fast as Q
def ev(fn,n=25):
 for _ in range(3): fn()
 torch.musa.synchronize(); g=torch.musa.MUSAGraph()
 with torch.musa.graph(g): fn()
 torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
 s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True); s.record()
 for _ in range(n): g.replay()
 e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n
M,K=192,17408
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
v=torch.full((M,),16384,device='musa',dtype=torch.int32)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
for sample,bits,target,chunk in [(2048,16,720,1024),(2048,16,720,2048),(2048,12,680,2048),(2048,12,700,2048),(2048,12,660,2048),(1024,12,700,2048)]:
    try:
      def fn(): qsa_select_blocks_fast(logits,v,out,sample=sample,bits=bits,target=target,chunk=chunk)
      t=ev(fn)
      ws=get_workspace(logits.device,M,1024)
      # count actual fails after full call
      fn(); torch.musa.synchronize()
      print(f"sample={sample} bits={bits} target={target} chunk={chunk}: {t:.4f} ms fails={int(ws['fail'].sum())} cntmax={int(ws['cnt'].max())}", flush=True)
    except Exception as ex: print("FAIL",sample,bits,target,chunk,type(ex).__name__,str(ex)[:80])
