import torch, torch_musa, time, gc
torch.musa.set_device(0)
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention as qsa_native
import qsa_kv8bit as kv8

PAGE=576; D=256; HQ=4; TOPK=2051

def run(name, seq):
    page=PAGE
    nb=(seq+page-1)//page
    stride=page*512
    torch.manual_seed(21)
    key=torch.randn(seq,1,D,dtype=torch.bfloat16,device='musa')
    val=torch.randn(seq,1,D,dtype=torch.bfloat16,device='musa')
    slots=torch.arange(seq,dtype=torch.int64,device='musa')
    sb=torch.zeros(nb*stride,dtype=torch.bfloat16,device='musa')
    sf=torch.zeros(nb*stride,dtype=torch.uint8,device='musa')
    kvb=torch.as_strided(sb,size=(nb,1,page,512),stride=(stride,512,512,1))
    kvf=torch.as_strided(sf,size=(nb,1,page,512),stride=(stride,512,512,1))
    kcb,vcb=kvb.transpose(1,2).split(D,dim=-1)
    kcf,vcf=kvf.transpose(1,2).split(D,dim=-1)
    one=torch.ones((),dtype=torch.float32,device='musa')
    ops.reshape_and_cache_flash(key,val,kcb,vcb,slots,'auto',one,one)
    kv8.qsa8_reshape_and_cache(key,val,kcf,vcf,slots,k_scale=1.0,v_scale=1.0)
    # 64 requests share the same physical blocks
    R=64; q=torch.randn(R,HQ,D,dtype=torch.bfloat16,device='musa'); gate=torch.randn_like(q)
    bt=torch.arange(nb,dtype=torch.int32,device='musa').unsqueeze(0).expand(R,-1).contiguous()
    t2r=torch.arange(R,dtype=torch.int32,device='musa')
    li=torch.full((R,TOPK+1),-1,dtype=torch.int32,device='usb' if False else 'musa')
    start=max(0,seq-TOPK); cnt=seq-start
    li[:,:cnt]=torch.arange(start,seq,dtype=torch.int32,device='musa')[None,:]
    li[:,TOPK]=cnt
    outb=torch.empty_like(q); outf=torch.empty_like(q)
    def fb(): qsa_native(q,kcb,vcb,li,bt,t2r,False,outb,output_gate=gate)
    def ff(): kv8.qsa8_sparse_paged_attention(q,kcf,vcf,li,bt,t2r,False,outf,k_scale=1.0,v_scale=1.0,output_gate=gate)
    fb(); ff(); torch.musa.synchronize()
    d=(outb.float()-outf.float()); rel=(d.pow(2).sum().sqrt()/outb.float().pow(2).sum().sqrt()).item()
    cos=(torch.sum(outb.float()*outf.float())/(outb.float().norm()*outf.float().norm())).item()
    def timed(fn,it=10,warm=3):
        for _ in range(warm): fn()
        torch.musa.synchronize(); s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(it): fn()
        e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/it
    tb=timed(fb); tf=timed(ff)
    print(f"[{name}] seq={seq} rows={R} selected={cnt} nb={nb} rel_l2={rel:.4e} cos={cos:.7f} "
          f"bf16={tb:.4f}ms/layer 8bit={tf:.4f}ms/layer ratio={tf/tb:.3f} "
          f"mem_now={torch.musa.memory_allocated()/1e6:.1f}MB peak={torch.musa.max_memory_allocated()/1e6:.1f}MB", flush=True)
    del key,val,slots,sb,sf,kvb,kvf,kcb,vcb,kcf,vcf,q,gate,bt,t2r,li,outb,outf
    gc.collect(); torch.musa.empty_cache()

run('perf64_2k', 2048)
run('perf64_68k', 69632)
print('PERF_PEAK', torch.musa.max_memory_allocated()/1e6, flush=True)
