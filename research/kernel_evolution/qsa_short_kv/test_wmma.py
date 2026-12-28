import torch, triton, triton.language as tl, sys, time
sys.path.insert(0,'.')
from test_correct import make_inputs
from qsa_shared_kv import qsa_shared_kv_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
import qsa_shared_kv as mod

# test passing en_wmma=True kwarg on a tiny dot kernel
@triton.jit
def dot_k(a,b,c,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    am=tl.arange(0,BM); an=tl.arange(0,BN); ak=tl.arange(0,BK)
    aa=tl.load(a+am[:,None]*BK+ak[None,:]); bb=tl.load(b+ak[:,None]*BN+an[None,:])
    cc=tl.dot(aa,bb)
    tl.store(c+am[:,None]*BN+an[None,:], cc.to(tl.bfloat16))
a=torch.randn(16,256,dtype=torch.bfloat16,device='musa'); b=torch.randn(256,32,dtype=torch.bfloat16,device='musa'); c=torch.empty(16,32,dtype=torch.bfloat16,device='musa')
try:
    dot_k[(1,)](a,b,c,BM=16,BN=32,BK=256,num_warps=8,num_stages=2,en_wmma=True)
    torch.musa.synchronize()
    print("kwarg en_wmma works, err=", (c.float()-a.float()@b.float()).abs().max().item(), flush=True)
except Exception as e:
    print("kwarg en_wmma failed:", type(e).__name__, str(e)[:300], flush=True)
