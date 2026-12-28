import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
@triton.jit
def k_dot(k_ptr, q_ptr, out_ptr, BN: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    pid=tl.program_id(0)
    cols=tl.arange(0,BN); dims=tl.arange(0,D); nq=tl.arange(0,NQ)
    keys=tl.load(k_ptr + (pid*BN+cols)[:,None]*D + dims[None,:])
    q=tl.load(q_ptr + dims[:,None]*NQ + nq[None,:])
    s=tl.dot(keys,q,out_dtype=tl.float32)
    tl.store(out_ptr + (pid*BN+cols)[:,None]*NQ + nq[None,:], s)
k=torch.randn((64*128,),device='musa',dtype=torch.bfloat16)
q=torch.randn((128*16,),device='musa',dtype=torch.bfloat16)
o=torch.empty((64*16,),device='musa',dtype=torch.float32)
h=k_dot[(1,)](k,q,o,BN=64,D=128,NQ=16,num_warps=4)
torch.musa.synchronize()
print("asm keys", h.asm.keys())
s=h.asm['ttgir']
print(s[:4000])
mubin=h.asm.get('mubin')
if mubin is not None:
    print('mubin len', len(mubin))
    # search ascii strings? print first bytes
    print(type(mubin), repr(mubin[:100]) if isinstance(mubin,(bytes,bytearray)) else mubin)
