import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm.triton_utils import tl, triton
from test_correct import make_inputs

@triton.jit(do_not_specialize=["num_cache_blocks","num_requests","table_width","stride_table_req","num_rows"])
def gather_kernel(
    k_cache_ptr, v_cache_ptr, indices_ptr, block_table_ptr, token_to_req_ptr, out_ptr,
    stride_k_block, stride_k_token, stride_k_head,
    stride_v_block, stride_v_token, stride_v_head,
    stride_indices_row, stride_table_req,
    num_rows, num_cache_blocks, num_requests, table_width,
    TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0); split_id = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    request = tl.load(token_to_req_ptr + row_i64)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row_i64 * stride_indices_row + TOPK)
    valid_count = tl.minimum(tl.maximum(valid_count, 0), TOPK)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    tile_end = tl.cdiv(valid_count, BLOCK_N)
    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(indices_ptr + row_i64 * stride_indices_row + columns,
                                mask=columns < TOPK, other=-1)
        logical_token = tl.where(columns < valid_count, logical_token, -1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token - logical_page * PAGE_SIZE
        valid = (request >= 0) & (request < num_requests) & (logical_token >= 0) & (logical_page < table_width)
        pp = tl.load(block_table_ptr + safe_request.to(tl.int64) * stride_table_req
                     + tl.minimum(logical_page, tl.maximum(table_width - 1, 0)).to(tl.int64),
                     mask=valid, other=-1)
        valid = valid & (pp >= 0) & (pp < num_cache_blocks)
        safe_page = tl.maximum(pp, 0).to(tl.int64)
        safe_offset = page_offset.to(tl.int64)
        kp = (k_cache_ptr + safe_page[None, :] * stride_k_block
              + safe_offset[None, :] * stride_k_token + dim_offsets[:, None].to(tl.int64))
        keys = tl.load(kp, mask=valid[None, :], other=0.0)
        vp = (v_cache_ptr + safe_page[:, None] * stride_v_block
              + safe_offset[:, None] * stride_v_token + dim_offsets[None, :].to(tl.int64))
        vals = tl.load(vp, mask=valid[:, None], other=0.0)
        acc += tl.sum(keys.to(tl.float32), axis=1) + tl.sum(vals.to(tl.float32), axis=0)
    tl.store(out_ptr + row_i64 * NUM_SPLITS + split_id, tl.sum(acc, axis=0))

def sync(): torch.musa.synchronize()
def timed(fn, iters=20, warm=3):
    for _ in range(warm): fn()
    sync()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); sync()
    return s.elapsed_time(e)/iters

if __name__ == "__main__":
    torch.musa.set_device(0)
    q,k,v,bt,t2r,gate,idx = make_inputs([3]*64,[32768]*64,544,seed=123)
    M=192; TOPK=2051
    for bn in [32,64]:
        for splits in [4,8,16]:
            for nw in [2,4]:
                out = torch.empty(M*splits, dtype=torch.float32, device='musa')
                try:
                    def g():
                        gather_kernel[(M,splits)](k,v,idx,bt,t2r,out,
                            k.stride(0),k.stride(1),k.stride(2),
                            v.stride(0),v.stride(1),v.stride(2),
                            idx.stride(0),bt.stride(0),
                            M,k.shape[0],bt.shape[0],bt.shape[1],
                            TOPK=TOPK,PAGE_SIZE=544,HEAD_DIM=256,NUM_SPLITS=splits,BLOCK_N=bn,
                            num_warps=nw,num_stages=1)
                    g(); sync()
                    ms=timed(g,15,3)
                    gb=192*2051*1024/ms/1e6
                    print(f"gather bn{bn} s{splits} w{nw}: {ms:.4f} ms -> {gb:.1f} GB/s",flush=True)
                except Exception as ex:
                    print(f"gather bn{bn} s{splits} w{nw} FAIL {type(ex).__name__} {str(ex)[:120]}",flush=True)

@triton.jit
def attn_mb(q_ptr,k_ptr,v_ptr,o_ptr,iters, BM:tl.constexpr,BN:tl.constexpr,D:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ad=tl.arange(0,D)
    q=tl.load(q_ptr+am[:,None]*D+ad[None,:])
    k=tl.load(k_ptr+an[:,None]*D+ad[None,:])
    v=tl.load(v_ptr+an[:,None]*D+ad[None,:])
    acc=tl.zeros((BM,D),tl.float32); m=tl.full((BM,),-1e20,tl.float32); l=tl.zeros((BM,),tl.float32)
    for i in range(iters):
        s=tl.dot(q,tl.trans(k))
        s=s*0.0625
        m2=tl.maximum(m,tl.max(s,1))
        p=tl.math.exp2(s-m2[:,None])
        acc=tl.dot(p.to(tl.bfloat16),v,acc=acc)
        m=m2; l=l+tl.sum(p,1)
    tl.store(o_ptr+pid*BM*D+am[:,None]*D+ad[None,:],(acc/tl.maximum(l,1e-9)[:,None]).to(tl.bfloat16))

@triton.jit
def attn_mb_split(q_ptr,k_ptr,v_ptr,o_ptr,iters, BM:tl.constexpr,BN:tl.constexpr,D:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ad=tl.arange(0,D); ah=tl.arange(0,D//2)
    q0=tl.load(q_ptr+am[:,None]*D+ah[None,:])
    q1=tl.load(q_ptr+am[:,None]*D+ah[None,:]+D//2)
    k0=tl.load(k_ptr+an[:,None]*D+ah[None,:])
    k1=tl.load(k_ptr+an[:,None]*D+ah[None,:]+D//2)
    v0=tl.load(v_ptr+an[:,None]*D+ah[None,:])
    v1=tl.load(v_ptr+an[:,None]*D+ah[None,:]+D//2)
    acc0=tl.zeros((BM,D//2),tl.float32); acc1=tl.zeros((BM,D//2),tl.float32)
    m=tl.full((BM,),-1e20,tl.float32); l=tl.zeros((BM,),tl.float32)
    for i in range(iters):
        s=tl.dot(q0,tl.trans(k0))+tl.dot(q1,tl.trans(k1))
        s=s*0.0625
        m2=tl.maximum(m,tl.max(s,1))
        p=tl.math.exp2(s-m2[:,None])
        pb=p.to(tl.bfloat16)
        acc0=tl.dot(pb,v0,acc=acc0)
        acc1=tl.dot(pb,v1,acc=acc1)
        m=m2; l=l+tl.sum(p,1)
    inv=1.0/tl.maximum(l,1e-9)
    tl.store(o_ptr+pid*BM*D+am[:,None]*D+ah[None,:],(acc0*inv[:,None]).to(tl.bfloat16))
    tl.store(o_ptr+pid*BM*D+am[:,None]*D+ah[None,:]+D//2,(acc1*inv[:,None]).to(tl.bfloat16))

@triton.jit
def attn_mb_kt(q_ptr,k_ptr,v_ptr,o_ptr,iters, BM:tl.constexpr,BN:tl.constexpr,D:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ad=tl.arange(0,D)
    q=tl.load(q_ptr+am[:,None]*D+ad[None,:])
    acc=tl.zeros((BM,D),tl.float32); m=tl.full((BM,),-1e20,tl.float32); l=tl.zeros((BM,),tl.float32)
    for i in range(iters):
        # load K in [BN,D] orientation then transpose
        k=tl.load(k_ptr+an[:,None]*D+ad[None,:])
        s=tl.dot(q,tl.trans(k))
        s=s*0.0625
        m2=tl.maximum(m,tl.max(s,1))
        p=tl.math.exp2(s-m2[:,None])
        v=tl.load(v_ptr+an[:,None]*D+ad[None,:])
        acc=tl.dot(p.to(tl.bfloat16),v,acc=acc)
        m=m2; l=l+tl.sum(p,1)
    tl.store(o_ptr+pid*BM*D+am[:,None]*D+ad[None,:],(acc/tl.maximum(l,1e-9)[:,None]).to(tl.bfloat16))

@triton.jit
def attn_mb_pipe(q_ptr,k_ptr,v_ptr,o_ptr,iters, BM:tl.constexpr,BN:tl.constexpr,D:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ad=tl.arange(0,D)
    q=tl.load(q_ptr+am[:,None]*D+ad[None,:])
    acc=tl.zeros((BM,D),tl.float32); m=tl.full((BM,),-1e20,tl.float32); l=tl.zeros((BM,),tl.float32)
    for i in tl.range(iters, num_stages=2):
        k=tl.load(k_ptr+an[:,None]*D+ad[None,:])
        s=tl.dot(q,tl.trans(k))
        s=s*0.0625
        m2=tl.maximum(m,tl.max(s,1))
        p=tl.math.exp2(s-m2[:,None])
        v=tl.load(v_ptr+an[:,None]*D+ad[None,:])
        acc=tl.dot(p.to(tl.bfloat16),v,acc=acc)
        m=m2; l=l+tl.sum(p,1)
    tl.store(o_ptr+pid*BM*D+am[:,None]*D+ad[None,:],(acc/tl.maximum(l,1e-9)[:,None]).to(tl.bfloat16))
