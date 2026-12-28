import os, torch, time
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_select_paged_decode, _qsa_mqa_paged_uniform_kernel, _qsa_topk_musa,
    _qsa_mask_logits_musa_kernel, _qsa_copy_topk_musa_kernel,
)
import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as qi

PAGE=136
PTW=128
COLUMNS=PAGE*PTW

def make(M, q_len, visible, page=136, ptw=128, M_extra=0):
    num_reqs=M//q_len
    torch.manual_seed(0)
    blocks=ptw+4
    k_cache=torch.randn((blocks, page, 1, 128), device='musa', dtype=torch.bfloat16)
    q=torch.randn((M,4,128), device='musa', dtype=torch.bfloat16)
    bt=torch.zeros((num_reqs, ptw), device='musa', dtype=torch.int32)
    for p in range(ptw):
        bt[:,p]=p % blocks
    vis=torch.full((M,), visible, device='musa', dtype=torch.int32)
    out=torch.empty((M,512), device='musa', dtype=torch.int32)
    return q,k_cache,bt,vis,out

def ev(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

def graph_ev(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        fn()
    torch.musa.synchronize()
    g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

for M,q_len,vis,ptw in [(192,3,16640,128),(192,3,8192,64),(64,1,16640,128),(256,4,16640,128),(192,3,375,128)]:
    q,k,bt,v,out=make(M,q_len,vis,page=PAGE,ptw=ptw)
    # warm
    for _ in range(2):
        qsa_select_paged_decode(q,k,bt,v,2048,4,q_len,out)
    torch.musa.synchronize()
    fe=ev(lambda: qsa_select_paged_decode(q,k,bt,v,2048,4,q_len,out))
    fg=graph_ev(lambda: qsa_select_paged_decode(q,k,bt,v,2048,4,q_len,out))
    print(f"BASE decode M={M} q={q_len} vis={vis} cols={ptw*PAGE}: eager={fe:.4f} ms graph={fg:.4f} ms", flush=True)
    # graphs of individual kernels with persistent buffers
    logits=torch.empty((M,ptw*PAGE), device='musa', dtype=torch.float32)
    masked=torch.empty_like(logits)
    scores=torch.empty((M,512), device='musa', dtype=torch.float32)
    inds=torch.empty((M,512), device='musa', dtype=torch.int64)
    # remove allocations from timing: monkey call pieces
    import triton
    def score():
        tpp=qi._decode_tiles_per_program(M//q_len, ptw*PAGE)
        dqp,nhp,bd=qi._qsa_mqa_padded_consts(q_len,4,128)
        grid=(M//q_len, triton.cdiv(ptw*PAGE, qi._DECODE_BLOCK_N*tpp))
        _qsa_mqa_paged_uniform_kernel[grid](
            q,k,bt,v,logits,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],*logits.stride()[:-1],
            PAGE_SIZE=PAGE,PAGE_TABLE_WIDTH=ptw,NUM_HEADS=4,HEAD_DIM=128,DECODE_QUERY_LEN=q_len,
            BLOCK_N=qi._DECODE_BLOCK_N,TILES_PER_PROG=tpp,STAGES=2,NUM_COLUMNS=ptw*PAGE,
            DECODE_QUERY_LEN_PADDED=dqp,NUM_HEADS_PADDED=nhp,BLOCK_D=bd,num_warps=2)
    def topk_only():
        _qsa_topk_musa(logits,v,out,ptw*PAGE,masked,scores,inds)
    print(f"   score_only graph={graph_ev(score):.4f} ms  topk_only graph={graph_ev(topk_only):.4f} ms", flush=True)
