import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)
def graph_ev(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit(do_not_specialize=["stride_logits","stride_vis"])
def select_stage1(logits_ptr, vis_ptr, cand_ptr, cnt_ptr, stride_logits, stride_vis,
                  KMAX: tl.constexpr, TOPK: tl.constexpr, BITS: tl.constexpr,
                  CAP: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    vis = tl.load(vis_ptr + row * stride_vis)
    ncoll = tl.minimum(vis, KMAX)
    offs = tl.arange(0, KMAX)
    valid = offs < ncoll
    score = tl.load(logits_ptr + row.to(tl.int64)*stride_logits + offs, mask=valid, other=-1.0).to(tl.float32)
    u = score.to(tl.uint32, bitcast=True)
    key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
    prefix = tl.zeros((), dtype=tl.uint32)
    krem = TOPK
    # bitwise radix select of TOPK-th largest key prefix
    for b in tl.static_range(0, BITS):
        sh = 31 - b
        if b == 0:
            hi_ok = valid
        elif sh == 31:
            hi_ok = valid
        else:
            hi_ok = valid & ((key >> (sh + 1)) == (prefix >> (sh + 1)))
        ones = hi_ok & (((key >> sh) & 1) == 1)
        c = tl.sum(ones.to(tl.int32), axis=0)
        if c >= krem:
            prefix = prefix | (1 << sh)
        else:
            krem = krem - c
    if BITS < 32:
        prefix = prefix & (tl.full((), 0xFFFFFFFF, dtype=tl.uint32) << (32 - BITS))
    match = valid & (key >= prefix)
    # compact via chunked scan to avoid full 16384 scan
    NCH: tl.constexpr = KMAX // CHUNK
    mc = tl.reshape(match.to(tl.int32), (NCH, CHUNK))
    kc = tl.reshape(key, (NCH, CHUNK))
    local = tl.cumsum(mc, axis=1) - 1
    cc = tl.sum(mc, axis=1)
    coff = tl.cumsum(cc, axis=0) - cc
    r = tl.arange(0, NCH)[:, None]
    j = tl.arange(0, CHUNK)[None, :]
    cols = r * CHUNK + j
    target = coff[:, None] + local
    low = (0xFFFFFFFF - cols.to(tl.int64))
    centered = kc.to(tl.int64) - 0x80000000
    packed = (centered << 32) | low
    m2 = mc > 0
    tl.store(cand_ptr + row.to(tl.int64)*CAP + target, packed, mask=m2 & (target < CAP))
    total = tl.sum(cc, axis=0)
    tl.store(cnt_ptr + row, total)

@triton.jit
def select_stage2(cand_ptr, cnt_ptr, out_ptr, CAP: tl.constexpr, TOPK: tl.constexpr,
                  VIS_STRIDE: tl.constexpr):
    row = tl.program_id(0)
    co = tl.arange(0, CAP)
    cnt = tl.load(cnt_ptr + row)
    sentinel = -9223372036854775808
    cand = tl.load(cand_ptr + row.to(tl.int64)*CAP + co)
    cand = tl.where(co < cnt, cand, sentinel)
    srt = tl.sort(cand, descending=True)
    low_s = srt & 0xFFFFFFFF
    idx = 0xFFFFFFFF - low_s
    centered_s = srt >> 32
    key_s = centered_s + 0x80000000
    finite = (key_s > 0x007FFFFF) & (key_s < 0xFF800000)
    ok = (srt != sentinel) & (idx >= 0) & (idx < CAP*1024) & finite
    tl.store(out_ptr + row.to(tl.int64)*TOPK + co.to(tl.int64),
             tl.where(ok, idx.to(tl.int32), -1), mask=co < TOPK)

def run(M=192, K=17408, visible=16384, need_sort=True):
    torch.manual_seed(0)
    logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
    vis=torch.full((M,),visible,device='musa',dtype=torch.int32)
    CAP=1024; BLOCK=16384
    cand=torch.empty((M,CAP),device='musa',dtype=torch.int64)
    cnt=torch.empty((M,),device='musa',dtype=torch.int32)
    out=torch.empty((M,512),device='musa',dtype=torch.int32)
    for BITS in [12,14,16,18,20]:
      for nw in [4,8]:
        for ch in [128,256,512]:
          try:
            def fn1():
                select_stage1[(M,)](logits,vis,cand,cnt,logits.stride(0),vis.stride(0),
                    KMAX=BLOCK,TOPK=512,BITS=BITS,CAP=CAP,CHUNK=ch,num_warps=nw)
            t1=graph_ev(fn1,n=15)
            def fn2():
                select_stage2[(M,)](cand,cnt,out,CAP=CAP,TOPK=512,VIS_STRIDE=1,num_warps=4)
            t2=graph_ev(fn2,n=15)
            print(f"BITS={BITS} nw={nw} ch={ch}: stage1={t1:.4f} stage2={t2:.4f} total={t1+t2:.4f}", flush=True)
          except Exception as ex:
            print(f"BITS={BITS} nw={nw} ch={ch}: FAIL {type(ex).__name__} {str(ex)[:100]}", flush=True)
            break
        else:
            continue
        break
    # correctness vs torch.topk for best simple config
    BITS=16; ch=256; nw=4
    def fn1():
        select_stage1[(M,)](logits,vis,cand,cnt,logits.stride(0),vis.stride(0),KMAX=BLOCK,TOPK=512,BITS=BITS,CAP=CAP,CHUNK=ch,num_warps=nw)
    def fn2():
        select_stage2[(M,)](cand,cnt,out,CAP=CAP,TOPK=512,VIS_STRIDE=1,num_warps=4)
    fn1(); fn2(); torch.musa.synchronize()
    ref=torch.full((M,512),-1,device='musa',dtype=torch.int32)
    for r in range(M):
        vals,ind=torch.topk(logits[r,:visible], min(512,visible), largest=True, sorted=True)
        ref[r,:ind.numel()]=ind.to(torch.int32)
    # compare sets and order
    eq_order=torch.equal(out,ref)
    set_bad=0; order_diff=0
    for r in range(M):
        a=out[r]; b=ref[r]
        sa=set(a[a>=0].tolist()); sb=set(b[b>=0].tolist())
        if sa!=sb: set_bad+=1
        elif not torch.equal(a,b): order_diff+=1
    print(f"exact_order={eq_order} set_bad_rows={set_bad} order_diff_rows={order_diff}")
    if set_bad:
        r=next(i for i in range(M) if set(out[i][out[i]>=0].tolist())!=set(ref[i][ref[i]>=0].tolist()))
        print("row",r,"cnt",int(cnt[r]),"ours",out[r,:10].tolist(),"ref",ref[r,:10].tolist())

if __name__=='__main__':
    run()
