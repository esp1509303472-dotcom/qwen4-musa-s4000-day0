import sys, torch, torch_musa
torch.musa.set_device(0)
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention as qsa_native
import qsa_kv8bit as kv8
R=int(sys.argv[1]); seq=int(sys.argv[2]) if len(sys.argv)>2 else 2048
page=576; D=256; HQ=4; TOPK=2048; nb=(seq+page-1)//page; stride=page*512
torch.manual_seed(21)
key=torch.randn(seq,1,D,dtype=torch.bfloat16,device='musa'); val=torch.randn_like(key)
slots=torch.arange(seq,dtype=torch.int64,device='musa')
sb=torch.zeros(nb*stride,dtype=torch.bfloat16,device='musa'); sf=torch.zeros(nb*stride,dtype=torch.uint8,device='musa')
kvb=torch.as_strided(sb,size=(nb,1,page,512),stride=(stride,512,512,1)); kvf=torch.as_strided(sf,size=(nb,1,page,512),stride=(stride,512,512,1))
kcb,vcb=kvb.transpose(1,2).split(D,dim=-1); kcf,vcf=kvf.transpose(1,2).split(D,dim=-1)
one=torch.ones((),dtype=torch.float32,device='musa')
ops.reshape_and_cache_flash(key,val,kcb,vcb,slots,'auto',one,one); kv8.qsa8_reshape_and_cache(key,val,kcf,vcf,slots,k_scale=1.0,v_scale=1.0)
q=torch.randn(R,HQ,D,dtype=torch.bfloat16,device='musa'); gate=torch.randn_like(q)
bt=torch.arange(nb,dtype=torch.int32,device='musa').unsqueeze(0).expand(R,-1).contiguous(); t2r=torch.arange(R,dtype=torch.int32,device='musa')
start=max(0,seq-TOPK); cnt=seq-start
li=torch.full((R,TOPK+1),-1,dtype=torch.int32,device='musa'); li[:,:cnt]=torch.arange(start,seq,dtype=torch.int32,device='musa')[None,:]; li[:,TOPK]=cnt
outb=torch.empty_like(q); outf=torch.empty_like(q)
def timed(fn,it=8,warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize(); s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/it
tb=timed(lambda: qsa_native(q,kcb,vcb,li,bt,t2r,False,outb,output_gate=gate))
print('R',R,'seq',seq,'bf16',tb, flush=True)
for bn,sp,w in [(32,8,1),(32,8,2),(32,8,4),(32,4,2),(32,4,4),(64,4,2),(64,4,4),(32,16,4),(32,64,4),(32,16,2)]:
    tiles=(TOPK+bn-1)//bn; sp2=min(sp,tiles)
    kv8._select_config8=lambda *a, _r=(bn,w,tiles,sp2): _r
    try:
        outf.zero_(); kv8.qsa8_sparse_paged_attention(q,kcf,vcf,li,bt,t2r,False,outf,k_scale=1.0,v_scale=1.0,output_gate=gate)
        t=timed(lambda: kv8.qsa8_sparse_paged_attention(q,kcf,vcf,li,bt,t2r,False,outf,k_scale=1.0,v_scale=1.0,output_gate=gate))
        print(f'  bn={bn} sp={sp2} w={w}: {t:.4f} ms ratio={t/tb:.2f}', flush=True)
    except Exception as e:
        print(f'  bn={bn} sp={sp2} w={w}: FAIL {type(e).__name__} {str(e)[:120]}', flush=True)
