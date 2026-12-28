import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
@triton.jit
def k_scalar(k_ptr, q_ptr, out_ptr, BN: tl.constexpr, D: tl.constexpr):
    pid=tl.program_id(0)
    cols=tl.arange(0,BN); dims=tl.arange(0,D)
    keys=tl.load(k_ptr + (pid*BN+cols)[:,None]*D + dims[None,:]).to(tl.float32)
    q=tl.load(q_ptr + dims).to(tl.float32)
    dot=tl.sum(keys*q[None,:], axis=1)
    tl.store(out_ptr + pid*BN + cols, dot)
k=torch.randn((64*128,),device='musa',dtype=torch.bfloat16)
q=torch.randn((128,),device='musa',dtype=torch.bfloat16)
o=torch.empty((64,),device='musa',dtype=torch.float32)
h=k_scalar[(1,)](k,q,o,BN=64,D=128,num_warps=2)
torch.musa.synchronize()
print("asm keys", h.asm.keys())
for key in ['ttgir','llir','ptx']:
    if key in h.asm:
        s=h.asm[key]
        print("====",key,len(s))
        print(s[:5000])
