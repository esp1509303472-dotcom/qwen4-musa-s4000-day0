import os, sys, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
def ev(fn,n=10,warm=2):
    for _ in range(warm): fn()
    torch.musa.synchronize(); g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

PAGE=136; PTW=128; COLS=PTW*PAGE; REQS=64; QLEN=3; BN=64; NW=2
k=torch.randn((REQS*PTW+4, PAGE, 1, 128),device='musa',dtype=torch.bfloat16)*0.5
bt=torch.empty((REQS,PTW),device='musa',dtype=torch.int32)
for r in range(REQS):
    bt[r]=torch.arange(PTW,device='musa',dtype=torch.int32)+r*PTW
qbuf=torch.randn((REQS*QLEN,4,128),device='musa',dtype=torch.bfloat16)
vis=torch.full((REQS*QLEN,),16640,device='musa',dtype=torch.int32)
pos=torch.full((REQS*QLEN,),66560,device='musa',dtype=torch.int64)
logits=torch.empty((REQS*QLEN,COLS),device='musa',dtype=torch.float32)
grid=(REQS, triton.cdiv(COLS,BN))

@triton.jit(do_not_specialize=["K","page_size","table_width","num_cache_blocks","stride_qbuf_row","stride_cache_block","stride_cache_token","stride_table_req","stride_logits_row","stride_vis","stride_short_pos"])
def k_v0(q_buf_ptr,k_cache_ptr,block_table_ptr,visible_ptr,short_pos_ptr,logits_ptr,
    stride_qbuf_row,stride_cache_block,stride_cache_token,stride_table_req,stride_logits_row,stride_vis,stride_short_pos,
    K,page_size,table_width,num_cache_blocks,QLEN:tl.constexpr,HEADS:tl.constexpr,HEAD_DIM:tl.constexpr,BN:tl.constexpr,TPP:tl.constexpr,SHORT_SEQ:tl.constexpr):
    req=tl.program_id(0); tile_base=tl.program_id(1)*TPP
    dims=tl.arange(0,HEAD_DIM)
    max_pos=tl.full((),-1,dtype=tl.int64)
    for t in tl.static_range(0,QLEN):
        row_t=req*QLEN+t
        p_t=tl.load(short_pos_ptr+row_t*stride_short_pos)
        max_pos=tl.maximum(max_pos,p_t)
    if max_pos<SHORT_SEQ: return
    max_vis=tl.zeros((),dtype=tl.int32)
    for t in tl.static_range(0,QLEN):
        row_t=req*QLEN+t
        v_t=tl.load(visible_ptr+row_t*stride_vis)
        max_vis=tl.maximum(max_vis,v_t)
    cols_off=tl.arange(0,BN)
    for it in tl.range(0,TPP):
        tile=tile_base+it; cols=tile*BN+cols_off
        live=(cols<K)&(cols<max_vis)
        logical_page=cols//page_size; page_off=cols-logical_page*page_size
        in_table=live&(logical_page<table_width)
        physical=tl.load(block_table_ptr+req.to(tl.int64)*stride_table_req+logical_page.to(tl.int64),mask=in_table,other=-1)
        ok=in_table&(physical>=0)&(physical<num_cache_blocks)
        safe_phys=tl.maximum(physical,0).to(tl.int64)
        keys=tl.load(k_cache_ptr+safe_phys[:,None]*stride_cache_block+page_off[:,None].to(tl.int64)*stride_cache_token+dims[None,:],mask=ok[:,None],other=0.0,eviction_policy="evict_first").to(tl.float32)
        for t in tl.static_range(0,QLEN):
            row_t=req*QLEN+t
            v_t=tl.load(visible_ptr+row_t*stride_vis)
            q_base=q_buf_ptr+row_t.to(tl.int64)*stride_qbuf_row
            acc01=tl.zeros((BN,),dtype=tl.float32)
            for h in tl.static_range(0,2):
                qv=tl.load(q_base+h*HEAD_DIM+dims).to(tl.float32)
                dot=tl.sum(keys*qv[None,:],axis=1)
                acc01+=tl.maximum(dot,0.0)
            acc23=tl.zeros((BN,),dtype=tl.float32)
            for h in tl.static_range(2,4):
                qv=tl.load(q_base+h*HEAD_DIM+dims).to(tl.float32)
                dot=tl.sum(keys*qv[None,:],axis=1)
                acc23+=tl.maximum(dot,0.0)
            acc=acc01+acc23
            tl.store(logits_ptr+row_t.to(tl.int64)*stride_logits_row+cols,acc,mask=live&(cols<v_t))

@triton.jit
def k_v1(q_buf_ptr,k_cache_ptr,block_table_ptr,visible_ptr,logits_ptr,
    PAGE:tl.constexpr,PTW:tl.constexpr,COLS:tl.constexpr,STRIDE_KB:tl.constexpr,STRIDE_KT:tl.constexpr,
    QLEN:tl.constexpr,HEADS:tl.constexpr,HEAD_DIM:tl.constexpr,BN:tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    dims=tl.arange(0,HEAD_DIM); cols_off=tl.arange(0,BN)
    cols=tile*BN+cols_off
    live=cols<COLS
    logical_page=cols//PAGE; page_off=cols-logical_page*PAGE
    physical=tl.load(block_table_ptr+req*PTW+logical_page,mask=live,other=-1)
    ok=live&(physical>=0)
    keys=tl.load(k_cache_ptr+physical.to(tl.int64)[:,None]*STRIDE_KB+page_off[:,None].to(tl.int64)*STRIDE_KT+dims[None,:],mask=ok[:,None],other=0.0).to(tl.float32)
    for t in tl.static_range(0,QLEN):
        row_t=req*QLEN+t
        q_base=q_buf_ptr+row_t*4*HEAD_DIM
        acc01=tl.zeros((BN,),dtype=tl.float32)
        for h in tl.static_range(0,2):
            qv=tl.load(q_base+h*HEAD_DIM+dims).to(tl.float32)
            dot=tl.sum(keys*qv[None,:],axis=1)
            acc01+=tl.maximum(dot,0.0)
        acc23=tl.zeros((BN,),dtype=tl.float32)
        for h in tl.static_range(2,4):
            qv=tl.load(q_base+h*HEAD_DIM+dims).to(tl.float32)
            dot=tl.sum(keys*qv[None,:],axis=1)
            acc23+=tl.maximum(dot,0.0)
        tl.store(logits+(row_t)*COLS+cols,acc01+acc23,mask=live)

@triton.jit
def k_v2(k_cache_ptr,block_table_ptr,logits_ptr,PAGE:tl.constexpr,PTW:tl.constexpr,COLS:tl.constexpr,BN:tl.constexpr,STRIDE_KB:tl.constexpr,STRIDE_KT:tl.constexpr,D:tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1); dims=tl.arange(0,D); cols=tile*BN+tl.arange(0,BN); live=cols<COLS
    pg=cols//PAGE; off=cols-pg*PAGE
    phys=tl.load(block_table_ptr+req*PTW+pg,mask=live,other=-1)
    keys=tl.load(k_cache_ptr+phys.to(tl.int64)[:,None]*STRIDE_KB+off[:,None].to(tl.int64)*STRIDE_KT+dims[None,:],mask=live[:,None],other=0.0).to(tl.float32)
    tl.store(logits_ptr+req*COLS+cols,tl.sum(keys,axis=1),mask=live)

def fn0(): k_v0[grid](qbuf,k,bt,vis,pos,logits,qbuf.stride(0),k.stride(0),k.stride(1),bt.stride(0),logits.stride(0),vis.stride(0),pos.stride(0),COLS,PAGE,PTW,k.shape[0],QLEN=QLEN,HEADS=4,HEAD_DIM=128,BN=BN,TPP=1,SHORT_SEQ=2048,num_warps=NW,num_stages=1)
def fn1(): k_v1[grid](qbuf,k,bt,vis,logits,PAGE=PAGE,PTW=PTW,COLS=COLS,STRIDE_KB=PAGE*128,STRIDE_KT=128,QLEN=QLEN,HEADS=4,HEAD_DIM=128,BN=BN,num_warps=NW)
def fn2(): k_v2[grid](k,bt,logits,PAGE=PAGE,PTW=PTW,COLS=COLS,BN=BN,STRIDE_KB=PAGE*128,STRIDE_KT=128,D=128,num_warps=NW)
for name,fn in [('v0_module_like',fn0),('v1_constexpr',fn1),('v2_load_only_tbl',fn2)]:
    try: print(name, f"{ev(fn):.3f} ms")
    except Exception as e: print(name,"ERR",type(e).__name__,str(e)[:200])
