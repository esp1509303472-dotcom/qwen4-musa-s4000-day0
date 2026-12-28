import torch, torch_musa, traceback
torch.musa.set_device(0)
from vllm.triton_utils import tl, triton

@triton.jit
def k_basic(src_ptr, dst_f32_ptr, dst_bf16_ptr, dst_f16_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(dst_f32_ptr + offs, x, mask=m)
    y = x.to(tl.bfloat16)
    tl.store(dst_bf16_ptr + offs, y, mask=m)
    z = x.to(tl.float16)
    tl.store(dst_f16_ptr + offs, z, mask=m)

@triton.jit
def k_dec_u8(src_ptr, dst_f32_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src_ptr + offs, mask=m, other=0)
    v = b.to(tl.int32)
    f = v.to(tl.float32)
    tl.store(dst_f32_ptr + offs, f, mask=m)

@triton.jit
def k_dec_i8(src_ptr, dst_f32_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src_ptr + offs, mask=m, other=0)
    v = b.to(tl.int32)
    f = v.to(tl.float32)
    tl.store(dst_f32_ptr + offs, f, mask=m)

@triton.jit
def k_store_bf16(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(dst_ptr + offs, x.to(tl.bfloat16), mask=m)

def run(name, fn):
 print('===',name,flush=True)
 try:
  fn(); torch.musa.synchronize(); print('OK',name,flush=True)
 except Exception as e:
  print('FAIL',name,type(e).__name__,str(e)[:500],flush=True)

n=128
src=torch.randn(n, dtype=torch.bfloat16, device='musa')
df=torch.empty(n,dtype=torch.float32,device='musa')
db=torch.empty(n,dtype=torch.bfloat16,device='musa')
dh=torch.empty(n,dtype=torch.float16,device='musa')
def f1(): k_basic[(2,)](src,df,db,dh,n,BLOCK=64,num_warps=2)
def f2():
 u=torch.arange(n,dtype=torch.uint8,device='musa')
 k_dec_u8[(2,)](u,df,n,BLOCK=64,num_warps=2)
def f3():
 i=torch.randint(-128,127,(n,),dtype=torch.int8,device='musa')
 k_dec_i8[(2,)](i,df,n,BLOCK=64,num_warps=2)
def f4(): k_store_bf16[(2,)](src,db,n,BLOCK=64,num_warps=2)
run('bf16->f32/bf16/f16',f1)
run('u8->f32',f2)
run('i8->f32',f3)
run('f32->bf16 store',f4)
if True:
 try:
  print('f1 diff bf16', (db.cpu().float()-src.cpu().float()).abs().max().item())
 except: pass
