import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _qsa_mqa_paged_uniform_kernel, _qsa_mqa_padded_consts

PAGE=136; PTW=128; COLUMNS=PAGE*PTW; M=192; q_len=3; num_reqs=64; visible=16640
def make():
    torch.manual_seed(0)
    blocks=PTW+4
    k_cache=torch.randn((blocks,PAGE,1,128),device='musa',dtype=torch.bfloat16)
    q=torch.randn((M,4,128),device='musa',dtype=torch.bfloat16)
    bt=(torch.arange(PTW,device='musa',dtype=torch.int32).unsqueeze(0).repeat(num_reqs,1))%blocks
    vis=torch.full((M,),visible,device='musa',dtype=torch.int32)
    logits=torch.empty((M,COLUMNS),device='musa',dtype=torch.float32)
    return q,k_cache,bt,vis,logits
q,k,bt,v,logits=make()

def graph_ev(fn, n=10, warm=2):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

dqp,nhp,bd=_qsa_mqa_padded_consts(q_len,4,128)
print("padded",dqp,nhp,bd)
for BN in [32,64,128]:
  for TPP in [1,2,4]:
    for nw in [1,2,4,8]:
      for ST in [1,2]:
        if BN*TPP > COLUMNS*2: continue
        grid=(num_reqs, triton.cdiv(COLUMNS, BN*TPP))
        def fn():
            _qsa_mqa_paged_uniform_kernel[grid](
                q,k,bt,v,logits,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],*logits.stride()[:-1],
                PAGE_SIZE=PAGE,PAGE_TABLE_WIDTH=PTW,NUM_HEADS=4,HEAD_DIM=128,DECODE_QUERY_LEN=q_len,
                BLOCK_N=BN,TILES_PER_PROG=TPP,STAGES=ST,NUM_COLUMNS=COLUMNS,
                DECODE_QUERY_LEN_PADDED=dqp,NUM_HEADS_PADDED=nhp,BLOCK_D=bd,num_warps=nw)
        try:
            ms=graph_ev(fn)
            print(f"BN={BN:3d} TPP={TPP} warps={nw} stages={ST} grid={grid[0]}x{grid[1]}: {ms:.3f} ms", flush=True)
        except Exception as ex:
            print(f"BN={BN} TPP={TPP} warps={nw} st={ST} ERR {type(ex).__name__}: {str(ex)[:80]}", flush=True)
