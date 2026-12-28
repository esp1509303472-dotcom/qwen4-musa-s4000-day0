import os, sys, torch
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_k_8bit_kv')
from vllm.triton_utils import tl, triton
import qsa_kv8bit as kv8
from test_correct import make_inputs, metrics
from qsa_splitd import qsa_sparse_packed_splitd_attention, warmup_packed_splitd
from qsa_sparse_kv import qsa_sparse_attention, warmup_qsa_sparse
from qsa_packed_kv import qsa_sparse_packed_attention, warmup_qsa_packed
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

@triton.jit
def enc_kernel(x_ptr,y_ptr,scale,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(x_ptr+offs,mask=offs<n,other=0.0).to(tl.float32)
    y=kv8.fp32_to_e4m3(x,scale)
    tl.store(y_ptr+offs,y,mask=offs<n)

@triton.jit
def dec_kernel(x_ptr,y_ptr,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(x_ptr+offs,mask=offs<n,other=0)
    y=kv8.e4m3_to_bf16(x)
    tl.store(y_ptr+offs,y,mask=offs<n)

def build_fp8_cache(page_size, num_blocks, seed=9, k_scale=1.0, v_scale=1.0):
    kv_page_elems=512
    block_stride=kv_page_elems*page_size
    total=(num_blocks-1)*block_stride+page_size*kv_page_elems
    torch.manual_seed(seed)
    kv_bf=torch.empty(total,dtype=torch.bfloat16,device='musa')
    chunk=64*1024*1024
    for s in range(0,total,chunk):
        kv_bf[s:s+chunk].normal_(0,1)
    kv_u8=torch.empty(total,dtype=torch.uint8,device='musa')
    enc_kernel[(triton.cdiv(total,1024),)](kv_bf,kv_u8,k_scale,total,BLOCK=1024,num_warps=4)
    kv_dec=torch.empty(total,dtype=torch.bfloat16,device='musa')
    dec_kernel[(triton.cdiv(total,1024),)](kv_u8,kv_dec,total,BLOCK=1024,num_warps=4)
    torch.musa.synchronize()
    # decoded K should be byte * k_scale if scaled; but dec gives raw byte val. scale tests skip here
    def view(flat):
        vv=torch.as_strided(flat,size=(num_blocks,page_size,1,512),
                            stride=(block_stride,512,page_size*512,1))
        return vv.split(256,dim=-1)
    ku8,vu8=view(kv_u8); kb,vb=view(kv_dec)
    return ku8,vu8,kb,vb,kv_u8,kv_dec

def main():
    torch.musa.set_device(0)
    for page in [544,288,576]:
        seqs=[max(3,x) for x in [3072,1500,700,40,3,1,2048,512]]
        q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*8,seqs,page,seed=8,mode="correlated",corr=0.8,return_cpu_meta=True)
        M=q.shape[0]; ref=torch.empty_like(q)
        qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate)
        torch.musa.synchronize()
        out=torch.empty_like(q)
        # bf16 splitd
        warmup_packed_splitd(M,3,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True)
        qsa_sparse_packed_splitd_attention(q,k,v,idx,bt,t2r,gate,out,row_group=3,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
        torch.musa.synchronize(); m=metrics(out,ref)
        print(f"bf16 splitd p{page}: max={m['max_abs']:.2e} rel={m['rel_l2']:.3e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
        # bf16 packed (non splitd)
        warmup_qsa_packed(M,3,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True)
        qsa_sparse_packed_attention(q,k,v,idx,bt,t2r,gate,out,row_group=3,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
        torch.musa.synchronize(); m=metrics(out,ref)
        print(f"bf16 packed p{page}: max={m['max_abs']:.2e} rel={m['rel_l2']:.3e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
        # bf16 per-row
        warmup_qsa_sparse(M,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True)
        qsa_sparse_attention(q,k,v,idx,bt,t2r,gate,out,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
        torch.musa.synchronize(); m=metrics(out,ref)
        print(f"bf16 row    p{page}: max={m['max_abs']:.2e} rel={m['rel_l2']:.3e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
        del q,k,v,bt,t2r,gate,idx,meta,ref,out; torch.musa.empty_cache()
    # fp8 tests
    for page in [544,288,576]:
        num_blocks=32
        ku8,vu8,kb,vb,kv_u8,kv_dec=build_fp8_cache(page,num_blocks,seed=9)
        seqs=[max(3,min(x,page*2)) for x in [1500,700,40,3,1,512,1024,256]]
        q,_,_,bt,t2r,gate,idx,meta=make_inputs([3]*8,seqs,page,seed=11,mode="correlated",corr=0.8,return_cpu_meta=True,num_blocks=num_blocks)
        # ensure block table entries <num_blocks
        bt=bt.remainder(num_blocks)
        out_fp=torch.empty_like(q); out_bf=torch.empty_like(q)
        warmup_packed_splitd(24,3,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True,is_fp8=True)
        qsa_sparse_packed_splitd_attention(q,ku8,vu8,idx,bt,t2r,gate,out_fp,row_group=3,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,k_scale=1.0,v_scale=1.0)
        torch.musa.synchronize()
        warmup_packed_splitd(24,3,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True,is_fp8=False)
        qsa_sparse_packed_splitd_attention(q,kb,vb,idx,bt,t2r,gate,out_bf,row_group=3,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
        torch.musa.synchronize()
        m=metrics(out_fp,out_bf)
        print(f"fp8-vs-dequant splitd p{page}: max={m['max_abs']:.2e} mean={m['mean_abs']:.2e} rel={m['rel_l2']:.3e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
        # per-row fp8
        warmup_qsa_sparse(24,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True,is_fp8=True)
        qsa_sparse_attention(q,ku8,vu8,idx,bt,t2r,gate,out_fp,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,k_scale=1.0,v_scale=1.0)
        torch.musa.synchronize()
        warmup_qsa_sparse(24,4,1,256,device='musa:0',num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True,page_size=page,sync=True,is_fp8=False)
        qsa_sparse_attention(q,kb,vb,idx,bt,t2r,gate,out_bf,num_splits=2,block_n=32,num_warps=2,num_stages=1,en_wmma=True)
        torch.musa.synchronize(); m=metrics(out_fp,out_bf)
        print(f"fp8-vs-dequant row     p{page}: max={m['max_abs']:.2e} mean={m['mean_abs']:.2e} rel={m['rel_l2']:.3e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
        del ku8,vu8,kb,vb,kv_u8,kv_dec,q,bt,t2r,gate,idx,meta,out_fp,out_bf; torch.musa.empty_cache()

if __name__=="__main__": main()
