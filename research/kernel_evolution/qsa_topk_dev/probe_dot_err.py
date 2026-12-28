import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
@triton.jit
def dot_flat_k(k_ptr, q_ptr, out_ptr, stride_k_req, stride_k_row,
               BN: tl.constexpr, HEAD_DIM: tl.constexpr, NQ: tl.constexpr):
    pid = tl.program_id(0)
    req = tl.program_id(1)
    dims = tl.arange(0,HEAD_DIM)
    ncols = tl.arange(0,NQ)
    q = tl.load(q_ptr + req.to(tl.int64)*NQ*HEAD_DIM + ncols[:,None].to(tl.int64)*HEAD_DIM + dims[None,:])
    keys = tl.load(k_ptr + req.to(tl.int64)*stride_k_req + (pid*BN+tl.arange(0,BN))[:,None].to(tl.int64)*stride_k_row + dims[None,:])
    s = tl.dot(keys, q, out_dtype=tl.float32)
    tl.store(out_ptr + req.to(tl.int64)*stride_k_req + (pid*BN+tl.arange(0,BN))[:,None].to(tl.int64)*NQ + ncols[None,:], s)
num_reqs=64; visible=16384; BN=64; NQ=16
flat_k=torch.randn((num_reqs*visible,128),device='musa',dtype=torch.bfloat16)
q=torch.randn((num_reqs,NQ,128),device='musa',dtype=torch.bfloat16)
out=torch.empty((num_reqs,visible,NQ),device='musa',dtype=torch.float32)
try:
    dot_flat_k[(visible//BN, num_reqs)](flat_k,q,out,visible*128,128,BN=BN,HEAD_DIM=128,NQ=NQ,num_warps=4)
    torch.musa.synchronize(); print("OK")
except Exception as ex:
    import traceback; traceback.print_exc()
